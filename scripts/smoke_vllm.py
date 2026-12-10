"""Load the real model, generate, measure Sleep Mode, then generate after wake."""

import argparse
import asyncio
import json
from math import isfinite
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts.probe_baseline import load_config, load_tokenizer
from train.rollout_engine import QWEN_STOP_IDS, VLLMPolicyBackend


def memory_used(gpu_index):
    output = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu_index), "--query-gpu=memory.used",
         "--format=csv,noheader,nounits"], text=True,
    )
    return int(output.strip())


async def smoke(args):
    config = load_config(args.config)
    tokenizer = load_tokenizer(config, mock=False)
    for marker, token in zip(("<|im_end|>", "<|endoftext|>"), QWEN_STOP_IDS):
        assert tokenizer.encode(marker, add_special_tokens=False) == [token]
    prompt = tokenizer.encode(
        "<|im_start|>user\nWhat is the capital of Japan? Answer only the city.<|im_end|>\n"
        "<|im_start|>assistant\n",
        add_special_tokens=False,
    )
    metrics = {"before_load_mib": memory_used(args.gpu_index)}
    print(f"GPU before load: {metrics['before_load_mib']} MiB", flush=True)
    backend = VLLMPolicyBackend.from_config(config)
    try:
        async def generate(name):
            result = await backend.generate("coordinator", prompt, stop_token_id=QWEN_STOP_IDS[0])
            assert result.token_ids and len(result.token_ids) == len(result.logprobs)
            assert all(isfinite(value) for value in result.logprobs)
            assert result.stop_token_id in QWEN_STOP_IDS
            assert result.token_ids[-1] == result.stop_token_id
            text = tokenizer.decode(result.token_ids, skip_special_tokens=True)
            print(f"Generation {name}: {text!r}; finish={result.finish_reason}; stop={result.stop_token_id}; "
                  f"tokens={len(result.token_ids)}; logprobs={len(result.logprobs)}", flush=True)
            return {"text": text, "stop_token_id": result.stop_token_id, "tokens": len(result.token_ids)}

        metrics["generation_before_sleep"] = await generate("before sleep")
        metrics["awake_mib"] = memory_used(args.gpu_index)
        await backend.sleep(level=1)
        metrics["asleep_mib"] = memory_used(args.gpu_index)
        metrics["released_mib"] = metrics["awake_mib"] - metrics["asleep_mib"]
        print(f"GPU before sleep: {metrics['awake_mib']} MiB", flush=True)
        print(f"GPU after sleep(level=1): {metrics['asleep_mib']} MiB; freed={metrics['released_mib']} MiB", flush=True)
        assert metrics["released_mib"] > 0
        await backend.wake_up()
        metrics["woken_mib"] = memory_used(args.gpu_index)
        print(f"GPU after wake: {metrics['woken_mib']} MiB", flush=True)
        metrics["generation_after_wake"] = await generate("after wake")
        assert metrics["generation_after_wake"] == metrics["generation_before_sleep"]
    finally:
        backend.shutdown()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print("PASS vLLM Sleep Mode level 1 and wake generation", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/base_qwen3_8b.yaml")
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--output", type=Path)
    asyncio.run(smoke(parser.parse_args()))
