import asyncio
import json

import httpx
import pytest

from envs.openai_backend import OpenAICompatiblePolicyBackend
from envs.teacher_config import TeacherConfig
from scripts.collect_sft_raw import collect, load_existing, make_harness
from scripts.smoke_gateway import smoke_questions
from scripts.smoke_test import MockChatMLTokenizer


def test_smoke_selects_all_hops_with_minimal_replacement():
    rows = [{"id": str(i), "hops": n} for i, n in enumerate((3, 3, 2, 2, 3, 4))]
    assert [r["id"] for r in smoke_questions(rows, 5)] == ["0", "1", "2", "3", "5"]


def test_resume_partial_write_and_diagnostic_flags(tmp_path):
    token = MockChatMLTokenizer()
    rows = [{"id": f"id-{i}", "question": f"Question {i}?", "answer": "Tokyo",
             "answer_aliases": ["Tokyo"], "hops": 2 + i} for i in range(2)]
    calls = []
    project = {"searxng": {"cache_db_path": tmp_path / "search.sqlite"},
               "retriever": {}, "harness": {}}
    config = TeacherConfig("https://teacher.invalid/v1", "mock-key", concurrency=1)
    output = tmp_path / "raw.jsonl"

    def gateway(request):
        messages = json.loads(request.content)["messages"]
        last = messages[-1]["content"]
        calls.append(last)
        if last.startswith("Question:"):
            result = "<delegate>Initial lookup</delegate>"
        elif last.startswith("Searcher report: Insufficient"):
            result = "<delegate>Try a different query</delegate>"
        elif last.startswith("Searcher report: Tokyo"):
            result = "<answer>Tokyo</answer>"
        elif last.startswith("Task: Initial"):
            result = "<report>Insufficient evidence.</report>"
        elif last.startswith("Task: Try"):
            result = "<search>capital of Japan</search>"
        else:
            assert last.startswith("Search observation:")
            result = "<report>Tokyo is the capital.</report>"
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {
            "content": result, "reasoning_content": "Hidden for diagnosis" if "<search>" in result else None,
        }}]})

    def web(request):
        return httpx.Response(200, json={"results": [{"title": "Japan", "content": "Tokyo is the capital."}]})

    async def run():
        async with OpenAICompatiblePolicyBackend(config, token, transport=httpx.MockTransport(gateway)) as api:
            harness = make_harness(project, token, api)
            harness.retriever._transport = httpx.MockTransport(web)
            assert (await collect(harness, token, api, rows[:1], output))["added"] == 1
            with output.open("ab") as stream:
                stream.write(b'{"question_id": "broken')
            summary = await collect(harness, token, api, rows, output)
            assert (summary["n"], summary["skipped"], summary["added"]) == (2, 1, 1)
            assert summary["reason_block_rate"] == 0
            assert summary["answered_rate"] == 1
            assert summary["search_cache_hit_rate"] == .5
            initials = [message.splitlines()[0] for message in calls if message.startswith("Question:")]
            assert initials.count("Question: Question 0?") == initials.count("Question: Question 1?") == 1
            with pytest.raises(FileExistsError):
                await collect(harness, token, api, rows, output, resume=False)
    asyncio.run(run())
    records = [json.loads(line) for line in output.read_text().splitlines()]
    for record in records:
        assert record["answer_score"] == record["token_f1"] == record["em"] == 1
        assert record["has_retry_pattern"] and record["answer_in_raw_docs"] and record["answer_in_reports"]
        assert record["has_reasoning_content"] and not record["reasoning_in_raw_content"]
        assert record["trajectory_schema_version"] == 2
        subtrajectories = record["searcher_trajectories"]
        assert [sub["delegation_idx"] for sub in subtrajectories] == [1, 2]
        for sub in subtrajectories:
            context = sub["trajectory"]["chatml_context"]
            assert "Hidden for diagnosis" not in context and record["question"] not in context
        assert [turn["delegation_idx"] for turn in record["turns"] if turn["role"] == "searcher"] == [1, 2, 2]
        assert any(turn["raw_docs"] for turn in record["turns"])
    assert output.with_suffix(".summary.json").is_file()


def test_level1_and_level2_smoke_outputs(monkeypatch, tmp_path, capsys):
    from types import SimpleNamespace
    from scripts import smoke_gateway

    config = TeacherConfig("https://teacher.invalid/v1", "mock-key")
    project = {"searxng": {"cache_db_path": tmp_path / "search.sqlite"},
               "retriever": {}, "harness": {}, "vllm": {"max_model_len": 6144, "max_new_tokens": 384}}
    token = MockChatMLTokenizer()
    def gateway(request):
        messages = json.loads(request.content)["messages"]
        content = "OK" if len(messages) == 1 else "<reason>The city is identified. I can answer.</reason><answer>Tokyo</answer>"
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {
            "content": content, "reasoning_content": "Gateway reasoning",
        }}]})
    def make_backend(*args, **kwargs):
        return OpenAICompatiblePolicyBackend(*args, **kwargs, transport=httpx.MockTransport(gateway))

    monkeypatch.setattr(smoke_gateway, "load_teacher_config", lambda **kwargs: config)
    monkeypatch.setattr(smoke_gateway, "load_config", lambda path: project)
    monkeypatch.setattr(smoke_gateway, "load_tokenizer", lambda *args, **kwargs: token)
    monkeypatch.setattr(smoke_gateway, "OpenAICompatiblePolicyBackend", make_backend)
    data = tmp_path / "input.jsonl"
    rows = [{"id": str(i), "question": "Which city?", "answer": "Tokyo",
             "answer_aliases": ["Tokyo"], "hops": hop} for i, hop in enumerate((3, 3, 2, 2, 3, 4))]
    data.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    args = SimpleNamespace(input=data, config=None, model=None, concurrency=None, limit=5, output_dir=tmp_path)
    asyncio.run(smoke_gateway.main(args))
    output = capsys.readouterr().out
    assert "http_status=200" in output and "has_reasoning_content=True" in output
    assert "Protocol pass | 100.00%" in output and "Retriever cache hit | —" in output
    records = (tmp_path / "qwen3_235b_a22b_smoke.jsonl").read_text().splitlines()
    assert "reason_block_rate | 100.00% (5/5)" in output
    assert "Answered | 100.00%" in output
    assert len(records) == 5
    assert {json.loads(record)["hops"] for record in records} == {2, 3, 4}



def test_resume_rejects_legacy_trajectory_schema(tmp_path):
    output = tmp_path / "legacy.jsonl"
    old = json.dumps({"question_id": "id-0", "teacher_model": "Teacher"}) + "\n"
    output.write_text(old, encoding="utf-8")
    with output.open("r+b") as stream:
        with pytest.raises(ValueError, match="another trajectory schema"):
            load_existing(stream, "Teacher")
    assert output.read_text(encoding="utf-8") == old
