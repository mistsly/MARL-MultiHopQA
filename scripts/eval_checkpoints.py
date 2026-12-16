"""Evaluate multiple Multi-LoRA checkpoints on a full QA split inside one resident vLLM process."""

import argparse
import asyncio
import json
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter

import torch

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from envs.harness import EOS_TOKEN, TwoAgentHarness
from envs.retriever import build_retriever
from rewards.metrics import compute_em, compute_token_f1
from rewards.multihop_rewards import is_abstention
from scripts.probe_baseline import load_config, load_tokenizer
from train.rollout_engine import VLLMPolicyBackend

GIB = 2**30


def parse_checkpoint_spec(raw: str):
    parts = raw.split(":")
    if len(parts) == 2:
        name, root = parts
        base = Path(root)
        return name, base / "adapter_coord", base / "adapter_search"
    if len(parts) == 3:
        name, coord, search = parts
        return name, Path(coord), Path(search)
    raise ValueError(f"Invalid --checkpoint spec {raw!r}; expected NAME:DIR or NAME:COORD_DIR:SEARCH_DIR")


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


async def eval_one(backend, tokenizer, retriever, project, rows, concurrency):
    sem = asyncio.Semaphore(concurrency)
    started = perf_counter()

    async def run_row(row):
        async with sem:
            policy = backend.with_sampling(temperature=0.0, top_p=1.0, seed=42)
            harness = TwoAgentHarness(tokenizer, policy, retriever, **project["harness"])
            ep = await harness.run_episode(row["question"])
        em = compute_em(ep.final_answer, row["answer_aliases"])
        f1 = compute_token_f1(ep.final_answer, row["answer_aliases"])
        abstain = is_abstention(ep.final_answer) if ep.termination_reason == "answered" else False
        return {
            "id": row["id"],
            "hops": row.get("hops"),
            "em": em,
            "f1": f1,
            "answered": ep.termination_reason == "answered",
            "protocol_error": ep.termination_reason == "protocol_error",
            "abstention": abstain,
            "delegations": ep.num_delegations,
            "searches": ep.num_searches,
        }

    records = await asyncio.gather(*(run_row(row) for row in rows))
    summary = {
        "n": len(records),
        "em": mean(r["em"] for r in records),
        "token_f1": mean(r["f1"] for r in records),
        "answered_rate": mean(r["answered"] for r in records),
        "protocol_error_rate": mean(r["protocol_error"] for r in records),
        "abstention_rate": mean(r["abstention"] for r in records),
        "mean_delegations": mean(r["delegations"] for r in records),
        "mean_searches": mean(r["searches"] for r in records),
        "elapsed_sec": perf_counter() - started,
    }
    for hop in (2, 3, 4):
        sub = [r for r in records if r["hops"] == hop]
        if sub:
            summary[f"em_{hop}hop"] = mean(r["em"] for r in sub)
            summary[f"f1_{hop}hop"] = mean(r["f1"] for r in sub)
            summary[f"n_{hop}hop"] = len(sub)
    return summary, records


async def main_async(args):
    from vllm.lora.request import LoRARequest

    specs = [parse_checkpoint_spec(item) for item in args.checkpoints]
    for name, coord, search in specs:
        for role, path in (("coordinator", coord), ("searcher", search)):
            if not (path / "adapter_config.json").is_file():
                raise FileNotFoundError(f"{name} missing {role} adapter at {path}")

    rows = read_jsonl(args.split)
    if args.limit:
        rows = rows[:args.limit]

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
        raise RuntimeError(f"Insufficient free VRAM ({free_gib:.2f} GiB) for vLLM evaluation")
    project["vllm"]["gpu_memory_utilization"] = target_gib / total_gib
    print(f"eval_init: split={args.split} n={len(rows)} free={free_gib:.2f}GiB vllm_util={project['vllm']['gpu_memory_utilization']:.4f}", flush=True)

    retriever = build_retriever(project, tokenizer)
    backend = VLLMPolicyBackend.from_config(project, seed=42)
    results = {}
    per_item = {}
    active_ids = []
    next_id = 1
    try:
        for name, coord_path, search_path in specs:
            for old_id in active_ids:
                await backend.engine.remove_lora(old_id)
            active_ids = []
            c_req = LoRARequest(f"{name}_coord", next_id, str(coord_path.resolve()))
            next_id += 1
            if search_path.resolve() == coord_path.resolve():
                s_req = c_req
                reqs = [c_req]
            else:
                s_req = LoRARequest(f"{name}_search", next_id, str(search_path.resolve()))
                next_id += 1
                reqs = [c_req, s_req]
            for req in reqs:
                ok = await backend.engine.add_lora(req)
                if not ok:
                    raise RuntimeError(f"Failed to load LoRA {req}")
                active_ids.append(req.lora_int_id)
            backend.lora_requests = {"coordinator": c_req, "searcher": s_req}

            summary, records = await eval_one(backend, tokenizer, retriever, project, rows, args.concurrency)
            results[name] = summary
            per_item[name] = {r["id"]: r for r in records}
            print(f"[{name}] EM={summary['em']*100:.2f}% F1={summary['token_f1']*100:.2f}% "
                  f"(2h={summary.get('em_2hop', 0)*100:.1f}% 3h={summary.get('em_3hop', 0)*100:.1f}% 4h={summary.get('em_4hop', 0)*100:.1f}%) "
                  f"ans={summary['answered_rate']*100:.1f}% abst={summary['abstention_rate']*100:.1f}% "
                  f"del={summary['mean_delegations']:.2f} srch={summary['mean_searches']:.2f} ({summary['elapsed_sec']:.1f}s)", flush=True)
    finally:
        backend.shutdown()

    base_name = specs[0][0]
    base_map = per_item[base_name]
    for name in results:
        if name == base_name:
            continue
        cur_map = per_item[name]
        wins = sum(1 for k in base_map if cur_map[k]["em"] > base_map[k]["em"])
        losses = sum(1 for k in base_map if cur_map[k]["em"] < base_map[k]["em"])
        results[name][f"delta_em_vs_{base_name}"] = results[name]["em"] - results[base_name]["em"]
        results[name][f"delta_f1_vs_{base_name}"] = results[name]["token_f1"] - results[base_name]["token_f1"]
        results[name][f"paired_wins_vs_{base_name}"] = wins
        results[name][f"paired_losses_vs_{base_name}"] = losses

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved summary to {args.output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", type=Path, default=ROOT / "configs/base_qwen3_8b.yaml")
    parser.add_argument("--split", type=Path, default=ROOT / "data/splits/split_d_eval.jsonl")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-vram-util", type=float, default=0.62)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoints", nargs="+", required=True)
    asyncio.run(main_async(parser.parse_args()))
