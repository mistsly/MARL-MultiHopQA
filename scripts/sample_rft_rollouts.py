"""Generate schema-v2 rejection-sampling rollouts from a trained Multi-LoRA policy for Stage 3 SFT."""

import argparse
import asyncio
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from envs.harness import EOS_TOKEN, TwoAgentHarness
from envs.retriever import build_retriever
from rewards.metrics import compute_answer_score, compute_em, has_alias
from rewards.multihop_rewards import is_abstention
from scripts.collect_sft_raw import build_record
from scripts.probe_baseline import load_config, load_tokenizer
from train.rollout_engine import VLLMPolicyBackend

GIB = 2**30


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_done_ids(path: Path):
    if not path.exists():
        return set()
    done = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                done.add(json.loads(line)["question_id"])
    return done


def rank_episode(row, ep):
    aliases = row["answer_aliases"]
    answered = ep.termination_reason == "answered" and not ep.protocol_error_code
    abstain = is_abstention(ep.final_answer) if answered else True
    em = compute_em(ep.final_answer, aliases) if answered else 0.0
    score = compute_answer_score(ep.final_answer, aliases) if answered else 0.0
    in_reports = has_alias([sub.report_text for sub in ep.searcher_trajectories if sub.report_text], aliases)
    return (
        1 if answered else 0,
        0 if abstain else 1,
        em,
        1 if in_reports else 0,
        score,
        -ep.num_searches,
    )


async def wait_for_vram(min_free_gib: float):
    if min_free_gib <= 0:
        return
    streak = 0
    started = perf_counter()
    last_log = -300.0
    while True:
        free_bytes, _ = torch.cuda.mem_get_info(0)
        free_gib = free_bytes / GIB
        if free_gib >= min_free_gib:
            streak += 1
            if streak >= 3:
                print(f"[rft] Free VRAM {free_gib:.2f} GiB >= {min_free_gib:.2f} GiB, starting vLLM.", flush=True)
                return
        else:
            streak = 0
            elapsed = perf_counter() - started
            if elapsed - last_log >= 300.0:
                print(f"[rft] Waiting ({int(elapsed)}s): free={free_gib:.2f} < {min_free_gib:.2f} GiB", flush=True)
                last_log = elapsed
        await asyncio.sleep(1.0)


async def main_async(args):
    from vllm.lora.request import LoRARequest

    coord_dir = args.coord_lora or (args.checkpoint / "adapter_coord")
    search_dir = args.search_lora or (args.checkpoint / "adapter_search")
    for role, path in (("coordinator", coord_dir), ("searcher", search_dir)):
        if not (path / "adapter_config.json").is_file():
            raise FileNotFoundError(f"Missing {role} adapter at {path}")

    rows = read_jsonl(args.split)
    if args.limit:
        rows = rows[:args.limit]
    done = load_done_ids(args.output) if args.resume else set()
    pending = [row for row in rows if row["id"] not in done]
    print(f"[rft] split={args.split} total={len(rows)} done={len(done)} pending={len(pending)} k={args.k} T={args.temperature}", flush=True)
    if not pending:
        return

    await wait_for_vram(args.min_free_gib)

    project = load_config(args.base_config)
    tokenizer = load_tokenizer(project, mock=False)
    eos_ids = tokenizer.encode(EOS_TOKEN, add_special_tokens=False)
    if eos_ids != [151643]:
        raise ValueError(f"Expected EOS token 151643, got {eos_ids}")
    project["vllm"]["stop_token_ids"] = eos_ids

    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    free_gib, total_gib = free_bytes / GIB, total_bytes / GIB
    target_gib = min(total_gib * args.max_vram_util, free_gib - 3.0)
    if target_gib < 18.0:
        raise RuntimeError(f"Insufficient free VRAM ({free_gib:.2f} GiB) for RFT vLLM rollout")
    project["vllm"]["gpu_memory_utilization"] = target_gib / total_gib
    print(f"[rft] vllm_util={project['vllm']['gpu_memory_utilization']:.4f} free={free_gib:.2f}GiB", flush=True)

    retriever = build_retriever(project, tokenizer)
    backend = VLLMPolicyBackend.from_config(project, seed=args.seed)
    c_req = LoRARequest("rft_coord", 1, str(coord_dir.resolve()))
    s_req = c_req if search_dir.resolve() == coord_dir.resolve() else LoRARequest("rft_search", 2, str(search_dir.resolve()))
    try:
        for req in ({c_req.lora_int_id: c_req, s_req.lora_int_id: s_req}).values():
            if not await backend.engine.add_lora(req):
                raise RuntimeError(f"Failed to load LoRA {req}")
        backend.lora_requests = {"coordinator": c_req, "searcher": s_req}

        sem = asyncio.Semaphore(args.concurrency)
        rng = Random(args.seed)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        meta_backend = SimpleNamespace(
            config=SimpleNamespace(model=args.policy_label),
            temperature=args.temperature,
        )

        async def sample_question(row, seeds):
            t0 = perf_counter()

            async def one_rollout(seed):
                async with sem:
                    policy = backend.with_sampling(temperature=args.temperature, top_p=args.top_p, seed=seed)
                    harness = TwoAgentHarness(tokenizer, policy, retriever, **project["harness"])
                    return await harness.run_episode(row["question"])

            episodes = await asyncio.gather(*(one_rollout(s) for s in seeds))
            best_ep = max(episodes, key=lambda ep: rank_episode(row, ep))
            return build_record(row, best_ep, meta_backend, tokenizer, perf_counter() - t0)

        completed = 0
        em_hits = 0
        started = perf_counter()
        batch_size = max(args.concurrency, 32)
        mode = "a" if args.resume else "w"
        with args.output.open(mode, encoding="utf-8", buffering=1) as stream:
            for offset in range(0, len(pending), batch_size):
                chunk = pending[offset:offset + batch_size]
                seed_lists = [[rng.randrange(2**31) for _ in range(args.k)] for _ in chunk]
                records = await asyncio.gather(*(
                    sample_question(row, seeds) for row, seeds in zip(chunk, seed_lists, strict=True)
                ))
                for rec in records:
                    stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    completed += 1
                    em_hits += 1 if rec["em"] == 1.0 else 0
                if completed % 200 < batch_size or offset + batch_size >= len(pending):
                    elapsed = perf_counter() - started
                    print(
                        f"[rft] {completed}/{len(pending)} ({completed / len(pending) * 100:.1f}%) "
                        f"best-of-{args.k} EM={em_hits / completed * 100:.2f}% "
                        f"rate={completed / max(elapsed, 1e-6):.2f} q/s",
                        flush=True,
                    )
    finally:
        backend.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", type=Path, default=ROOT / "configs/base_qwen3_8b.yaml")
    parser.add_argument("--split", type=Path, default=ROOT / "data/splits/split_c_rft.jsonl")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--coord-lora", type=Path)
    parser.add_argument("--search-lora", type=Path)
    parser.add_argument("--policy-label", default="stage2_marl_best")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--max-vram-util", type=float, default=0.55)
    parser.add_argument("--min-free-gib", type=float, default=24.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    asyncio.run(main_async(parser.parse_args()))
