import asyncio
import json
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime

import httpx
import pytest

from envs import openai_backend
from envs.harness import ChatML, IM_END
from envs.openai_backend import GatewayError, OpenAICompatiblePolicyBackend
from envs.teacher_config import TeacherConfig, load_teacher_config
from scripts.smoke_test import MockChatMLTokenizer

CONFIG = TeacherConfig("https://teacher.invalid/v1", "mock-private-key")
TOKENIZER = MockChatMLTokenizer()


def reply(content="<answer>Tokyo</answer>", reasoning=None, finish="stop"):
    return httpx.Response(200, json={
        "choices": [{"message": {"content": content, "reasoning_content": reasoning}, "finish_reason": finish}],
        "usage": {"prompt_tokens": 30, "completion_tokens": 12},
    })


@pytest.mark.parametrize("reasoning_field", ["reasoning_content", "reasoning"])
def test_response_diagnostics_and_chatml_mask(reasoning_field):
    def handler(request):
        data = json.loads(request.content)
        assert data["messages"] == [{"role": "system", "content": "Role prompt"},
                                    {"role": "user", "content": "Question: Which city?"}]
        assert data["enable_thinking"] is False and data["stream"] is False
        response = reply("<answer>Tokyo</answer>" + IM_END)
        payload = response.json()
        message = payload["choices"][0]["message"]
        message[reasoning_field] = "PRIVATE GATEWAY REASONING"
        return httpx.Response(200, json=payload)

    async def run():
        async with OpenAICompatiblePolicyBackend(CONFIG, TOKENIZER, transport=httpx.MockTransport(handler)) as api:
            chat = ChatML(TOKENIZER, api)
            trajectory = chat.start("coordinator", "Role prompt", "Question: Which city?")
            events = []
            action = await chat.act(trajectory, events)
            assert action.content == "Tokyo"
            start, end = trajectory.turn_spans[0]
            assert TOKENIZER.decode(trajectory.input_ids[start:end]) == "<answer>Tokyo</answer>" + IM_END
            assert trajectory.loss_mask == [0]*start + [1]*(end-start) + [0]
            assert trajectory.logprobs[start:end] == [None]*(end-start)
            gateway = events[0]["gateway"]
            assert gateway["raw_content"].endswith(IM_END)
            assert gateway["reasoning_content"] == "PRIVATE GATEWAY REASONING"
            assert "PRIVATE GATEWAY REASONING" not in TOKENIZER.decode(trajectory.input_ids)
            assert (gateway["http_status"], gateway["prompt_tokens"], gateway["completion_tokens"]) == (200, 30, 12)
            assert gateway["finish_reason"] == "stop" and gateway["latency_ms"] >= 0
    asyncio.run(run())


def test_thinking_flag_downgrade_is_remembered(caplog):
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            return httpx.Response(400, json={"error": "unsupported field enable_thinking"})
        return reply()

    async def run():
        async with OpenAICompatiblePolicyBackend(CONFIG, TOKENIZER, transport=httpx.MockTransport(handler)) as api:
            result = await api.complete([])
            assert result["attempts"] == 2
            assert result["extra_body_supported"] is False
            await api.complete([])
    asyncio.run(run())
    assert [r.get("enable_thinking") for r in requests] == [False, None, None]
    assert "extra_body_supported=false" in caplog.text


@pytest.mark.parametrize("errors", [(429,), (502, 503), ("timeout",)])
def test_transient_errors_are_retried(errors):
    attempts = 0

    def handler(request):
        nonlocal attempts
        attempts += 1
        if attempts <= len(errors):
            status = errors[attempts - 1]
            if status == "timeout":
                raise httpx.ReadTimeout("mock timeout", request=request)
            return httpx.Response(status)
        return reply()

    async def run():
        async with OpenAICompatiblePolicyBackend(CONFIG, TOKENIZER, transport=httpx.MockTransport(handler)) as api:
            assert (await api.complete([]))["attempts"] == len(errors) + 1
    asyncio.run(run())


def test_permanent_failure_does_not_expose_payload():
    def handler(request):
        return httpx.Response(401, text=CONFIG.api_key)

    async def run():
        async with OpenAICompatiblePolicyBackend(CONFIG, TOKENIZER, transport=httpx.MockTransport(handler)) as api:
            with pytest.raises(GatewayError, match="HTTP 401") as caught:
                await api.complete([])
            assert CONFIG.api_key not in repr(caught.value.diagnostics)
            assert caught.value.diagnostics["attempts"] == 1
    asyncio.run(run())


def test_settings_read_json_dynamically_and_keep_key_out_of_repr(monkeypatch, tmp_path):
    path = tmp_path / "API-DUT.json"
    with pytest.raises(ValueError, match="configuration file is missing"):
        load_teacher_config(path)
    path.write_text("{}")
    with pytest.raises(ValueError, match="baseurl, API-key"):
        load_teacher_config(path)
    doc = {
        "baseurl": "https://teacher.invalid", "endpoint": "openai:///v1/chat/completions",
        "API-key": "from-file", "modelname": r"OtherModel\Qwen3-235B-A22B",
    }
    path.write_text(json.dumps(doc), encoding="utf-8")
    monkeypatch.setenv("TEACHER_API_KEY", "from-environment")
    config = load_teacher_config(path)
    assert config.api_key == "from-file"
    assert config.model == "Qwen3-235B-A22B"
    assert config.endpoint == "https://teacher.invalid/v1/chat/completions"
    assert config.concurrency == CONFIG.concurrency == 2 and "from-file" not in repr(config)

    doc["API-key"] = "rotated-key"
    path.write_text(json.dumps(doc), encoding="utf-8")
    config = load_teacher_config(path, model="OtherModel", concurrency=3)
    assert config.api_key == "rotated-key"
    assert (config.model, config.concurrency) == ("OtherModel", 3)


def test_settings_reject_endpoint_on_another_origin(tmp_path):
    path = tmp_path / "API-DUT.json"
    path.write_text(json.dumps({
        "baseurl": "https://teacher.invalid", "API-key": "mock",
        "endpoint": "https://other.invalid/v1/chat/completions",
    }))
    with pytest.raises(ValueError, match="same origin"):
        load_teacher_config(path)


def test_local_truncation_keeps_raw_text_and_response_stop():
    raw = "<answer>" + "Tokyo " * 12 + "</answer>"

    async def run():
        async with OpenAICompatiblePolicyBackend(
            CONFIG, TOKENIZER, max_context_tokens=20,
            transport=httpx.MockTransport(lambda request: reply(raw)),
        ) as api:
            ids = TOKENIZER.encode("<|im_start|>assistant\n")
            result = await api.generate("coordinator", ids, stop_token_id=TOKENIZER.specials[IM_END])
            assert result.finish_reason == "length"
            assert result.diagnostics["raw_content"] == raw
            assert result.diagnostics["finish_reason"] == "stop"
            assert result.diagnostics["local_context_limit"]
            assert result.token_ids[-1] == TOKENIZER.specials[IM_END]
    asyncio.run(run())



def test_retry_after_handles_delta_seconds_dates_and_invalid_values():
    assert openai_backend.retry_after_seconds("7") == 7
    assert openai_backend.retry_after_seconds("-5") == 0
    assert openai_backend.retry_after_seconds("invalid") == 0
    now = datetime.now(timezone.utc)
    assert 26 < openai_backend.retry_after_seconds(format_datetime(now + timedelta(seconds=30))) <= 30
    assert openai_backend.retry_after_seconds(format_datetime(now - timedelta(seconds=30))) == 0


def test_429_retries_six_times_with_retry_after_and_jitter(monkeypatch):
    clock = [0.]
    sleeps = []
    request_times = []

    async def advance(seconds):
        sleeps.append(seconds)
        clock[0] += seconds

    def handler(request):
        request_times.append(clock[0])
        attempt = len(request_times)
        if attempt < 6:
            return httpx.Response(429, headers={"Retry-After": "7"} if attempt == 1 else {})
        return reply()

    monkeypatch.setattr(openai_backend, "monotonic", lambda: clock[0])
    monkeypatch.setattr(openai_backend, "uniform", lambda low, high: high / 2)
    monkeypatch.setattr(openai_backend.asyncio, "sleep", advance)

    async def run():
        async with OpenAICompatiblePolicyBackend(CONFIG, TOKENIZER,
                                                 transport=httpx.MockTransport(handler)) as api:
            result = await api.complete([])
            assert result["attempts"] == 6 and result["rate_limit_responses"] == 5
    asyncio.run(run())
    assert sleeps == [7, 4.5, 9, 18, 30]
    assert request_times == [0, 7, 11.5, 20.5, 38.5, 68.5]


def test_next_request_honors_shared_cooldown_after_exhausted_429(monkeypatch):
    clock = [10.]
    hits = []

    async def advance(seconds):
        clock[0] += seconds

    def handler(request):
        hits.append(clock[0])
        return httpx.Response(429, headers={"Retry-After": "12"}) if len(hits) == 1 else reply()

    monkeypatch.setattr(openai_backend, "monotonic", lambda: clock[0])
    monkeypatch.setattr(openai_backend.asyncio, "sleep", advance)

    async def run():
        async with OpenAICompatiblePolicyBackend(CONFIG, TOKENIZER, max_attempts=1,
                                                 transport=httpx.MockTransport(handler)) as api:
            with pytest.raises(GatewayError, match="HTTP 429") as error:
                await api.complete([])
            assert error.value.diagnostics["attempts"] == 1
            assert (await api.complete([]))["http_status"] == 200
    asyncio.run(run())
    assert hits == [10, 22]
