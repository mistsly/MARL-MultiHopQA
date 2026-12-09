"""Run the Phase 1 checks on CPU using an offline mock policy."""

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
from envs.protocol import ProtocolError, SYSTEM_PROMPTS, parse_action
from envs.retriever import BaseRetriever, SearXNGRetriever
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
        "observatory city": "[Doc 1] Title: OBSERVATORY_SOURCE\nSnippet: The observatory is in Jaipur.",
        "Jaipur country": "[Doc 1] Title: ATLAS_SOURCE\nSnippet: Jaipur is in India.",
    }

    async def search(self, query):
        return self.replies[query]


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
    settings = {**config["searxng"], **config["retriever"], "tokenizer": tokenizer}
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
    turns = {
        "coordinator": [
            "<think>Find the city first.</think><delegate>Locate the observatory city.</delegate>",
            "<delegate>Identify the country containing that city.</delegate>",
            "<answer>India</answer>",
        ],
        "searcher": [
            "<search>observatory city</search>",
            "<report>City evidence indicates Jaipur.</report>",
            "<search>Jaipur country</search>",
            "<report>Country evidence indicates India.</report>",
        ],
    }
    question = "In which country is the observatory located?"
    retriever = ScriptedRetriever()

    def harness_for(script):
        return TwoAgentHarness(
            tokenizer, MockPolicyBackend(tokenizer, script), retriever, **config["harness"],
        )

    harness = harness_for(turns)
    result = await harness.run_episode(question)
    assert result.termination_reason == "answered" and result.final_answer == "India"
    assert (result.num_delegations, result.num_searches) == (2, 2)
    assert result.search_queries == ["observatory city", "Jaipur country"]

    def decode(ids):
        return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    for role, trajectory in result.trajectories.items():
        ids, mask, logprobs = trajectory.input_ids, trajectory.loss_mask, trajectory.logprobs
        assert len(ids) == len(mask) == len(logprobs)
        assert len(trajectory.turn_spans) == len(turns[role])
        expected_mask = [0] * len(ids)
        for (start, end), expected in zip(trajectory.turn_spans, turns[role]):
            assert decode(ids[start:end]) == expected + IM_END
            assert ids[end - 1] == harness.im_end
            assert ids[start - 1] != harness.im_end
            expected_mask[start:end] = [1] * (end - start)
        assert mask == expected_mask
        assert all((lp is not None) == bool(active) for lp, active in zip(logprobs, mask))
        owned = decode([token for token, active in zip(ids, mask) if active])
        context = decode([token for token, active in zip(ids, mask) if not active])
        assert owned.count(IM_END) == len(turns[role])
        assert all(prompt not in owned for prompt in SYSTEM_PROMPTS.values())
        assert question not in owned and "[Doc" not in owned
        assert "Searcher report:" not in owned and "Coordinator delegation:" not in owned
        assert SYSTEM_PROMPTS[role] in context and question in context
        if role == "coordinator":
            incoming_actions = ("report",)
            peer_messages = ("City evidence indicates Jaipur.", "Country evidence indicates India.")
            assert "OBSERVATORY_SOURCE" not in context and "ATLAS_SOURCE" not in context
        else:
            incoming_actions = ("delegate",)
            peer_messages = ("Locate the observatory city.", "Identify the country containing that city.")
            assert "OBSERVATORY_SOURCE" in context and "ATLAS_SOURCE" in context
        assert all(f"<{tag}>" not in owned for tag in incoming_actions)
        assert all(message in context and message not in owned for message in peer_messages)
        print(f"{role} loss_mask=1: {owned!r}")
        print(f"{role} loss_mask=0: {context!r}")

    unauthorized = await harness_for({"coordinator": ["<search>invalid</search>"]}).run_episode(question)
    assert unauthorized.termination_reason == "protocol_error"
    assert unauthorized.num_delegations == unauthorized.num_searches == 0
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
    print(f"PASS [3/4] Harness: delegates={result.num_delegations}, searches={result.num_searches}, "
          f"answer={result.final_answer!r}, unauthorized={unauthorized.termination_reason}")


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
    trajectory = result.trajectories["coordinator"]
    manual = (
        f"{IM_START}system\n{SYSTEM_PROMPTS['coordinator']}{IM_END}\n"
        f"{IM_START}user\nQuestion: {question}{IM_END}\n"
        f"{IM_START}assistant\n<answer>Jaipur</answer>{IM_END}\n"
    )
    assert trajectory.input_ids == encode(manual)
    start, end_pos = trajectory.turn_spans[0]
    assert trajectory.input_ids[start:end_pos] == encode("<answer>Jaipur</answer>") + end
    retriever = SearXNGRetriever(
        **config["retriever"], cache_db_path=Path(temp) / "tokenizer.sqlite", tokenizer=tokenizer,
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
