"""Async vLLM policy for Qwen3 ChatML rollouts."""

from random import Random
from uuid import uuid4

from envs.harness import BasePolicyBackend, Generation

QWEN_STOP_IDS = (151645, 151643)


class VLLMPolicyBackend(BasePolicyBackend):
    def __init__(
        self, engine, *, max_model_len=6144, max_new_tokens=384,
        temperature=0.0, top_p=1.0, seed=42, lora_requests=None, stop_token_ids=QWEN_STOP_IDS,
    ):
        self.engine = engine
        self.max_model_len = max_model_len
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.random = Random(seed)
        self.lora_requests = dict(lora_requests or {})
        self.stop_token_ids = tuple(stop_token_ids)

    @classmethod
    def from_config(cls, config, *, seed=42, lora_requests=None):
        from vllm import AsyncEngineArgs, AsyncLLMEngine

        settings = config["vllm"]
        args = AsyncEngineArgs(
            model=config["model_name_or_path"], dtype="bfloat16",
            generation_config="vllm", enable_lora=True, enable_sleep_mode=True,
            max_model_len=settings["max_model_len"],
            gpu_memory_utilization=settings["gpu_memory_utilization"],
            max_num_seqs=settings["max_num_seqs"], max_loras=2,
            max_lora_rank=config["lora"]["r"], seed=seed,
            logprobs_mode="raw_logprobs",
            enforce_eager=settings.get("enforce_eager", False),
            disable_log_stats=True,
        )
        engine = AsyncLLMEngine.from_engine_args(args)
        return cls(engine, max_model_len=settings["max_model_len"],
                   max_new_tokens=settings["max_new_tokens"], seed=seed,
                   lora_requests=lora_requests, stop_token_ids=settings.get("stop_token_ids", QWEN_STOP_IDS))

    def with_sampling(self, *, temperature, top_p, seed):
        return type(self)(
            self.engine, max_model_len=self.max_model_len, max_new_tokens=self.max_new_tokens,
            temperature=temperature, top_p=top_p, seed=seed, lora_requests=self.lora_requests,
            stop_token_ids=self.stop_token_ids,
        )

    async def generate(self, role, input_ids, *, stop_token_id):
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        if stop_token_id not in self.stop_token_ids:
            raise ValueError(f"Expected Qwen3 stop ID in {self.stop_token_ids}, got {stop_token_id}")
        max_tokens = min(self.max_new_tokens, self.max_model_len - len(input_ids))
        if max_tokens < 1:
            return Generation([], [], finish_reason="length")
        params = SamplingParams(
            temperature=self.temperature, top_p=self.top_p, max_tokens=max_tokens,
            stop_token_ids=list(self.stop_token_ids), seed=self.random.randrange(2**31),
            logprobs=0, detokenize=False, output_kind=RequestOutputKind.FINAL_ONLY,
        )
        output = None
        async for result in self.engine.generate(
            {"prompt_token_ids": list(input_ids)}, params, str(uuid4()),
            lora_request=self.lora_requests.get(role),
        ):
            if result.finished:
                output = result.outputs[0]
        if output is None:
            raise RuntimeError("vLLM ended the request without a final output")
        return align_completion(output)

    async def sleep(self, level=1):
        await self.engine.sleep(level=level)

    async def wake_up(self):
        await self.engine.wake_up()

    def shutdown(self):
        self.engine.shutdown()


def align_completion(output) -> Generation:
    ids = list(output.token_ids)
    scores = list(output.logprobs or [])
    stop = output.stop_reason if output.stop_reason in QWEN_STOP_IDS else None
    if ids and ids[-1] in QWEN_STOP_IDS:
        stop = ids[-1]
    elif stop is not None and len(scores) == len(ids) + 1 and stop in scores[-1]:
        ids.append(stop)
    if len(scores) != len(ids):
        raise RuntimeError(f"vLLM returned {len(ids)} token IDs and {len(scores)} logprob rows")
    return Generation(ids, [row[token].logprob for token, row in zip(ids, scores)],
                      finish_reason=output.finish_reason, stop_token_id=stop)
