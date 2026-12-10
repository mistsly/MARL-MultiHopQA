"""Run the data, retrieval, and POMDP smoke checks with a mock policy."""

import argparse
import asyncio
import json
from pathlib import Path
import re
import sqlite3
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from filelock import FileLock
import httpx
import yaml
from transformers import AutoTokenizer

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from envs.harness import IM_END, IM_START, MockPolicyBackend, TwoAgentHarness
from envs.protocol import ProtocolError, SYSTEM_PROMPTS, delegation_budget, parse_action
from envs.retriever import BaseRetriever, SearchResult, SearXNGRetriever
from scripts.prepare_data import FILENAMES, ROOT, SPLITS_DIR, prepare_data, validate_splits


class MockChatMLTokenizer:
    """Character tokenizer for the offline Harness test when Qwen is unavailable."""
    specials = {IM_START: 0x110000, IM_END: 0x110001}

    def encode(self, text, *, add_special_tokens=False):
        ids = []
        for part in re.split(r"(<\|im_start\|>|<\|im_end\|>)", text):
            if part in self.specials:
                ids.append(self.specials[part])
            else:
                ids.extend(map(ord, part))
        return ids

    def decode(self, ids, *, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        specials = {value: key for key, value in self.specials.items()}
        return "".join(specials[token] if token in specials else chr(token) for token in ids)


class ScriptedRetriever(BaseRetriever):
    replies = {
        "observatory city": ("OBSERVATORY_SOURCE", "The observatory is in Jaipur."),
        "Jaipur country": ("ATLAS_SOURCE", "Jaipur is in India."),
        "broad query": ("IRRELEVANT_SOURCE", "These results do not locate the observatory."),
    }

    def __init__(self):
        self.calls = []

    async def search(self, query):
        return (await self.search_with_docs(query)).observation

    async def search_with_docs(self, query, *, doc_id_start=1):
        self.calls.append((query, doc_id_start))
        title, content = self.replies[query]
        docs = [{"doc_id": i, "title": f"{title}_{i}", "content": content}
                for i in range(doc_id_start, doc_id_start + 3)]
        return SearchResult("\n".join(
            f"[Doc {doc['doc_id']}] Title: {doc['title']}\nSnippet: {doc['content']}" for doc in docs
        ), docs)


def data_check():
    prepare_data()
    exported = {}
    with FileLock(SPLITS_DIR / ".prepare.lock"):
        for name in FILENAMES:
            with (SPLITS_DIR / f"{name}.jsonl").open(encoding="utf-8") as file:
                exported[name] = [json.loads(line) for line in file]
    for rows in exported.values():
        for row in rows:
            assert set(row) == {"id", "question", "answer", "answer_aliases", "hops", "source"}
            assert row["hops"] in (2, 3, 4)
            assert isinstance(row["answer_aliases"], list) and row["answer"] in row["answer_aliases"]
            assert row["source"] == "MuSiQue-Ans"
    validate_splits(exported)
    print("PASS [1/4] exported MuSiQue splits validated", flush=True)


def load_local_tokenizer(configured):
    local = ROOT / configured
    model = str(local) if local.is_dir() else configured
    candidates = [model]
    bundled = ROOT / "data/raw/qwen3-8b-base-tokenizer"
    if configured == "Qwen/Qwen3-8B-Base" and bundled.is_dir():
        candidates.insert(0, str(bundled))
    for candidate in candidates:
        try:
            tokenizer = AutoTokenizer.from_pretrained(candidate, local_files_only=True)
        except (OSError, ValueError, ImportError) as exc:
            print(f"Local tokenizer unavailable at {candidate}: {str(exc).splitlines()[0]}")
        else:
            print(f"Loaded local tokenizer: {candidate}")
            return tokenizer
    return None


async def cache_check(config, tokenizer, temp):
    settings = {**config["searxng"], "top_k": config["retriever"]["top_k"],
                "max_obs_tokens": config["retriever"]["max_obs_tokens"], "tokenizer": tokenizer}
    cache_path = Path(temp) / Path(settings["cache_db_path"]).name
    settings["cache_db_path"] = cache_path
    retriever = SearXNGRetriever(**settings)
    query = "weather forecast"
    start = perf_counter()
    first = await retriever.search(query)
    source = "live SearXNG"
    if not first.startswith("[Doc 1]"):
        print(f"SearXNG at {settings['base_url']} did not return documents: {first}")
        print("Testing a scripted JSON response written to a fresh SQLite cache.")
        # An empty live result may already be cached. Keep the mock data isolated.
        cache_path = Path(temp) / "mock.sqlite"
        settings.update(cache_db_path=cache_path, proxy=None)
        calls = []

        def mock_response(request):
            calls.append(request)
            return httpx.Response(200, json={"results": [
                {"title": "Mock weather forecast", "content": "Sunny in this test response."}
            ]})

        retriever = SearXNGRetriever(**settings, transport=httpx.MockTransport(mock_response))
        start = perf_counter()
        first = await retriever.search(query)
        assert len(calls) == 1
        source = "mock SearXNG"
    elapsed_first = (perf_counter() - start) * 1000
    assert first.startswith("[Doc 1]"), first

    with sqlite3.connect(cache_path) as connection:
        normalized, raw, payload, created_at = connection.execute(
            "SELECT query_norm, raw_query, response_json, created_at FROM searxng_cache"
        ).fetchone()
    assert normalized == raw == query and created_at and json.loads(payload)

    def reject_http(request):
        raise AssertionError(f"Cache hit attempted HTTP: {request.url}")

    settings["proxy"] = None
    reopened = SearXNGRetriever(**settings, transport=httpx.MockTransport(reject_http))
    start = perf_counter()
    second = await reopened.search("  WEATHER   Forecast  ")
    elapsed_second = (perf_counter() - start) * 1000
    assert second == first
    assert elapsed_second < 5, f"SQLite cache hit took {elapsed_second:.3f} ms"
    print(f"PASS [2/4] {source}: cold={elapsed_first:.3f} ms, SQLite hit={elapsed_second:.3f} ms")


async def harness_check(config, tokenizer):
    question = "In which country is the nineteenth-century observatory located?"
    first_task = "<reason>Find the city first.</reason><delegate>Locate the observatory city from the name and period.</delegate>"
    second_task = "<delegate>Identify the country containing Jaipur.</delegate>"
    final = "<answer>India</answer>"
    city_report = "<report>City evidence indicates Jaipur [Doc 1].</report>"
    country_report = "<report>Country evidence indicates India [Doc 1].</report>"
    city_search = "<search>observatory city</search>"
    country_search = "<search>Jaipur country</search>"

    def decode(ids):
        return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def verify_trajectory(trajectory, expected, end_token, *, task=None):
        ids, mask, probs = trajectory.input_ids, trajectory.loss_mask, trajectory.logprobs
        assert len(ids) == len(mask) == len(probs)
        assert len(trajectory.turn_spans) == len(expected)
        rebuilt = [0] * len(ids)
        for (start, end), text in zip(trajectory.turn_spans, expected, strict=True):
            assert ids[end - 1] == end_token and decode(ids[start:end]) == text + IM_END
            rebuilt[start:end] = [1] * (end - start)
        assert rebuilt == mask
        assert all((score is not None) == bool(active) for score, active in zip(probs, mask))
        generated = decode([token for token, active in zip(ids, mask) if active])
        context = decode(ids)
        for prompt in SYSTEM_PROMPTS.values():
            assert prompt not in generated
        assert not any(s in generated for s in (question, "[Budget:", "Search observation:", "Searcher report:", "Title:", "Snippet:"))
        if task is not None:
            assert question not in context and f"Task: {task}" in context
            speakers = re.findall(re.escape(IM_START) + r"(system|user|assistant)\n", context)
            assert speakers[0] == "system"
            assert all(speaker == ("user" if i % 2 else "assistant")
                       for i, speaker in enumerate(speakers[1:], 1))
        else:
            assert question in context
            assert not re.search(r"\[Doc \d+\] Title:", context)
        return context

    async def run_case(label, coordinator, searcher, *, budget=None, few_shot=False):
        retriever = ScriptedRetriever()
        backend = MockPolicyBackend(tokenizer, {"coordinator": coordinator, "searcher": searcher})
        harness = TwoAgentHarness(tokenizer, backend, retriever, few_shot=few_shot,
                                  **(budget if budget is not None else config["harness"]))
        result = await harness.run_episode(question)
        coordinator_context = verify_trajectory(result.coordinator_trajectory, coordinator, harness.im_end)
        searcher_contexts = []
        consumed = 0
        for sub in result.searcher_trajectories:
            size = len(sub.trajectory.turn_spans)
            searcher_contexts.append(verify_trajectory(
                sub.trajectory, searcher[consumed:consumed + size], harness.im_end, task=sub.delegation_text,
            ))
            consumed += size
        assert consumed == len(searcher)
        print(f"  {label}: {result.termination_reason}, delegations={result.num_delegations}, "
              f"searches={result.num_searches}", flush=True)
        return result, retriever.calls, coordinator_context, searcher_contexts

    result, calls, coord, searchers = await run_case(
        "multi-hop answer", [first_task, second_task, final],
        [city_search, city_report, country_search, country_report], few_shot=True,
    )
    assert result.final_answer == "India" and [sub.termination_reason for sub in result.searcher_trajectories] == ["reported", "reported"]
    assert calls == [("observatory city", 1), ("Jaipur country", 1)]
    assert "[Budget: 4 delegations left]" in coord
    assert "OBSERVATORY_SOURCE" not in coord and "ATLAS_SOURCE" not in coord
    first, second = searchers
    assert "ATLAS_SOURCE" not in first and "Identify the country containing Jaipur." not in first
    assert "OBSERVATORY_SOURCE" not in second and "Locate the observatory city from the name and period." not in second
    assert "City evidence indicates Jaipur" not in second

    result, calls, _, searchers = await run_case(
        "miss then rewrite", [first_task, second_task, final],
        ["<search>broad query</search>", city_search,
         "<report>City evidence indicates Jaipur [Doc 4].</report>", country_search, country_report],
    )
    assert result.final_answer == "India"
    assert calls == [("broad query", 1), ("observatory city", 4), ("Jaipur country", 1)]
    assert [doc["doc_id"] for doc in result.searcher_trajectories[0].raw_docs] == list(range(1, 7))
    for i in range(1, 7):
        assert f"[Doc {i}] Title:" in searchers[0]
    assert "IRRELEVANT_SOURCE" not in searchers[1]

    budget = {"max_delegations": 1, "max_searches_per_task": 2, "max_searches": 1}
    result, calls, coord, searchers = await run_case(
        "zero budget finishes", [first_task, final], [city_search, city_report], budget=budget,
    )
    assert result.final_answer == "India" and len(calls) == 1
    assert "[Budget: 1 searches left for this task]" in searchers[0]
    assert "[Budget: 0 searches left. You must output <report> now" in searchers[0]
    assert "[Budget: 0 delegations left. You must output <answer> now.]" in coord

    result, calls, _, _ = await run_case(
        "zero search budget rejects search", [first_task], [city_search, country_search], budget=budget,
    )
    assert result.termination_reason == result.searcher_trajectories[0].termination_reason == "search_limit"
    assert calls == [("observatory city", 1)]
    result, calls, _, _ = await run_case(
        "zero delegation budget rejects delegation", [first_task, second_task], [city_search, city_report], budget=budget,
    )
    assert result.termination_reason == "delegation_limit" and len(result.searcher_trajectories) == len(calls) == 1
    unauthorized, calls, _, _ = await run_case("role authorization", ["<search>invalid</search>"], [])
    assert unauthorized.termination_reason == "protocol_error" and not calls
    for role, reply, expected in [
        ("coordinator", "plain text", "invalid_tags"),
        ("coordinator", "<delegate>unfinished", "invalid_tags"),
        ("coordinator", "<answer> </answer>", "empty_action"),
        ("searcher", "<answer>invalid</answer>", "unauthorized_action"),
    ]:
        try:
            parse_action(role, reply)
        except ProtocolError as exc:
            assert exc.code == expected
        else:
            raise AssertionError(f"Protocol accepted {reply}")
    print("PASS [3/4] Harness: strict POMDP, ChatML alternation, mask isolation, Doc IDs and budget boundaries")


async def tokenizer_check(config, tokenizer, temp):
    if tokenizer is None:
        print("SKIP [4/4] Qwen tokenizer unavailable locally; Harness used a mock tokenizer")
        return False

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    end, end_of_text = encode(IM_END), encode("<|endoftext|>")
    assert len(end) == len(end_of_text) == 1 and end != end_of_text
    for encoded, marker in [(end, IM_END), (end_of_text, "<|endoftext|>")]:
        assert tokenizer.decode(encoded, skip_special_tokens=False) == marker
    turns = {"coordinator": ["<answer>Jaipur</answer>"]}
    harness = TwoAgentHarness(tokenizer, MockPolicyBackend(tokenizer, turns), ScriptedRetriever())
    question = "Which city?"
    result = await harness.run_episode(question)
    trajectory = result.coordinator_trajectory
    manual = (
        f"{IM_START}system\n{SYSTEM_PROMPTS['coordinator']}{IM_END}\n"
        f"{IM_START}user\nQuestion: {question}\n{delegation_budget(4)}{IM_END}\n"
        f"{IM_START}assistant\n<answer>Jaipur</answer>{IM_END}\n"
    )
    assert trajectory.input_ids == encode(manual)
    start, end_pos = trajectory.turn_spans[0]
    assert trajectory.input_ids[start:end_pos] == encode("<answer>Jaipur</answer>") + end
    retriever = SearXNGRetriever(
        max_obs_tokens=config["retriever"]["max_obs_tokens"],
        cache_db_path=Path(temp) / "tokenizer.sqlite", tokenizer=tokenizer,
    )
    text = "[Doc 1] Title: Unicode\nSnippet: " + "证据🌦️ multilingual " * 500
    clipped = retriever.truncate(text)
    count = len(encode(clipped))
    assert clipped and text.startswith(clipped) and "\ufffd" not in clipped
    assert count <= retriever.max_obs_tokens < len(encode(text))
    print(f"PASS [4/4] Qwen ChatML: <|im_end|>={end[0]}, <|endoftext|>={end_of_text[0]}, "
          f"truncation={count}/{retriever.max_obs_tokens} tokens")
    return True


async def main(config_file):
    config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    data_check()
    tokenizer = load_local_tokenizer(config["model_name_or_path"])
    with TemporaryDirectory(prefix="agentic-rl-smoke-") as temp:
        await cache_check(config, tokenizer, temp)
        await harness_check(config, tokenizer or MockChatMLTokenizer())
        qwen_verified = await tokenizer_check(config, tokenizer, temp)
    print("Phase 1 smoke: " + ("4 PASS" if qwen_verified else "3 PASS, 1 SKIP"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/base_qwen3_8b.yaml")
    asyncio.run(main(parser.parse_args().config))
