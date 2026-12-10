"""OpenAI-compatible chat completions with local Qwen token alignment."""

import asyncio
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import logging
from math import isfinite
from random import uniform
from time import monotonic, perf_counter

import httpx

from envs.harness import IM_END, IM_START, BasePolicyBackend, Generation

LOGGER = logging.getLogger(__name__)
EMPTY_DIAGNOSTICS = {
    "raw_content": None, "reasoning_content": None, "finish_reason": None,
    "prompt_tokens": None, "completion_tokens": None,
}


def retry_after_seconds(value):
    """Read both delta-seconds and HTTP-date forms of Retry-After."""
    if not value:
        return 0.0
    try:
        delay = float(value)
    except ValueError:
        try:
            deadline = parsedate_to_datetime(value)
            if deadline.tzinfo is None:
                deadline = deadline.replace(tzinfo=timezone.utc)
            delay = (deadline - datetime.now(timezone.utc)).total_seconds()
        except (ValueError, TypeError, OverflowError):
            return 0.0
    return max(0.0, delay) if isfinite(delay) else 0.0


class GatewayError(RuntimeError):
    def __init__(self, diagnostics):
        self.diagnostics = diagnostics
        super().__init__(diagnostics["gateway_error"])


class OpenAICompatiblePolicyBackend(BasePolicyBackend):
    def __init__(self, config, tokenizer, *, temperature=0.2, max_tokens=384,
                 max_context_tokens=6144, max_attempts=6, transport=None):
        if min(max_tokens, max_context_tokens, max_attempts) <= 0 or not isfinite(temperature):
            raise ValueError("Teacher token budgets, attempts and temperature must be valid")
        self.config = config
        self.tokenizer = tokenizer
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_context_tokens = max_context_tokens
        self.max_attempts = max_attempts
        self.extra_body_supported = None
        self._semaphore = asyncio.Semaphore(config.concurrency)
        self._retry_not_before = 0.0
        base = config.base_url.rstrip("/")
        self.endpoint = config.endpoint or (base if base.endswith("/chat/completions") else base + "/chat/completions")
        self.client = httpx.AsyncClient(
            headers={"Authorization": f"Bearer {config.api_key}"},
            timeout=config.timeout_sec, trust_env=False, transport=transport,
        )

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self.client.aclose()

    def _diagnostics(self, started, status, attempts, **kwargs):
        return {**EMPTY_DIAGNOSTICS, "latency_ms": round((perf_counter() - started) * 1000, 3),
                "http_status": status, "attempts": attempts,
                "extra_body_supported": self.extra_body_supported, **kwargs}

    def _redact(self, value):
        return value.replace(self.config.api_key, "[REDACTED]") if isinstance(value, str) else None

    async def _wait_for_rate_limit(self):
        while (remaining := self._retry_not_before - monotonic()) > 0:
            await asyncio.sleep(remaining)

    async def complete(self, messages, *, max_tokens=None):
        payload = {"model": self.config.model, "messages": messages, "temperature": self.temperature,
                   "max_tokens": self.max_tokens if max_tokens is None else max_tokens, "stream": False}
        started, transient_failures, rate_limits, status = perf_counter(), 0, 0, None
        tried_without_flag = False
        for attempts in range(1, self.max_attempts + 1):
            thinking_flag = self.config.disable_thinking and self.extra_body_supported is not False and not tried_without_flag
            body = {**payload, "enable_thinking": False} if thinking_flag else payload
            try:
                async with self._semaphore:
                    await self._wait_for_rate_limit()
                    request_started = perf_counter()
                    response = await asyncio.wait_for(
                        self.client.post(self.endpoint, json=body), self.config.timeout_sec,
                    )
                    response_latency_ms = round((perf_counter() - request_started) * 1000, 3)
                    status = response.status_code
                    if status == 429:
                        rate_limits += 1
                        base_delay = min(30, 2 ** min(rate_limits, 5))
                        delay = max(min(30, base_delay + uniform(0, base_delay / 4)),
                                    retry_after_seconds(response.headers.get("Retry-After")))
                        self._retry_not_before = max(self._retry_not_before, monotonic() + delay)
                        LOGGER.warning("Teacher gateway HTTP 429 (attempt %d/%d), cooldown %.2fs",
                                       attempts, self.max_attempts, delay)
                if status == 400 and thinking_flag:
                    tried_without_flag = True
                    error = "Gateway HTTP 400"
                    if "enable_thinking" in response.text.lower():
                        self._mark_unsupported()
                    continue
                if response.is_success:
                    try:
                        data = response.json()
                        choice = data["choices"][0]
                        message = choice["message"]
                        usage = data.get("usage") or {}
                        if tried_without_flag:
                            self._mark_unsupported()
                        elif thinking_flag and self.extra_body_supported is None:
                            self.extra_body_supported = True
                        return self._diagnostics(
                            started, status, attempts, raw_content=self._redact(message.get("content")),
                            reasoning_content=self._redact(message.get("reasoning_content") or message.get("reasoning")),
                            finish_reason=choice.get("finish_reason"), prompt_tokens=usage.get("prompt_tokens"),
                            completion_tokens=usage.get("completion_tokens"),
                            response_latency_ms=response_latency_ms, rate_limit_responses=rate_limits,
                        )
                    except (ValueError, KeyError, TypeError, IndexError, AttributeError):
                        raise GatewayError(self._diagnostics(
                            started, status, attempts, gateway_error="Invalid chat-completion response",
                            rate_limit_responses=rate_limits,
                        )) from None
                error = f"Gateway HTTP {status}"
                if status == 429:
                    continue
                if not 500 <= status <= 599:
                    break
            except (TimeoutError, httpx.TransportError) as exc:
                status = None
                error = f"Gateway transport failure ({type(exc).__name__})"
            transient_failures += 1
            if attempts < self.max_attempts:
                await asyncio.sleep(min(30, 0.5 * 2 ** min(transient_failures - 1, 6)))
        raise GatewayError(self._diagnostics(started, status, attempts, gateway_error=error,
                                            rate_limit_responses=rate_limits))

    def _mark_unsupported(self):
        if self.extra_body_supported is not False:
            LOGGER.warning("Teacher gateway rejected enable_thinking; extra_body_supported=false")
        self.extra_body_supported = False

    def _messages(self, input_ids, end_id):
        start_id, = self.tokenizer.encode(IM_START, add_special_tokens=False)
        messages = []
        start = None
        for index, token in enumerate(input_ids):
            if token == start_id:
                start = index + 1
            elif token == end_id and start is not None:
                text = self.tokenizer.decode(input_ids[start:index], skip_special_tokens=False,
                                             clean_up_tokenization_spaces=False)
                role, separator, content = text.partition("\n")
                if not separator or role not in {"system", "user", "assistant"}:
                    raise ValueError("Invalid ChatML message for teacher gateway")
                messages.append({"role": role, "content": content})
                start = None
        return messages

    async def generate(self, role, input_ids, *, stop_token_id):
        # Reserve ChatML's end marker and the following newline.
        remaining = self.max_context_tokens - len(input_ids) - 2
        if remaining < 1:
            diagnostics = self._diagnostics(perf_counter(), None, 0, local_context_limit=True)
            return Generation([], [], finish_reason="length", diagnostics=diagnostics)
        try:
            diagnostics = await self.complete(
                self._messages(input_ids, stop_token_id), max_tokens=min(self.max_tokens, remaining),
            )
        except GatewayError as exc:
            return Generation([], [], finish_reason="backend_error", diagnostics=exc.diagnostics)
        text = diagnostics["raw_content"] or ""
        while text.rstrip().endswith(IM_END):
            text = text.rstrip()[:-len(IM_END)]
        ids = self.tokenizer.encode(text.replace("<|", "<\u200b|"), add_special_tokens=False)
        truncated = len(ids) > remaining
        diagnostics.update(local_context_limit=truncated, raw_qwen_tokens=len(ids) + 1)
        ids = ids[:remaining] + [stop_token_id]
        finish = "length" if truncated else diagnostics["finish_reason"]
        return Generation(ids, [None] * len(ids), finish_reason=finish,
                          stop_token_id=stop_token_id, diagnostics=diagnostics)
