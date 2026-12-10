"""Run a gateway health check and a small stratified teacher rollout smoke."""

import argparse
import asyncio
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from envs.openai_backend import GatewayError, OpenAICompatiblePolicyBackend
from envs.teacher_config import load_teacher_config
from scripts.collect_sft_raw import (
    DEFAULT_CONFIG, DEFAULT_INPUT, build_record, make_harness, model_slug, read_questions, summarize,
)
from scripts.prepare_data import write_jsonl
from scripts.probe_baseline import load_config, load_tokenizer, markdown


def smoke_questions(rows, limit):
    if limit < 1:
        raise ValueError("--limit must be positive")
    selected = rows[:limit]
    if limit >= 3:
        for hop in (2, 3, 4):
            hops = [row["hops"] for row in selected]
            substitute = next((row for row in rows[limit:] if row["hops"] == hop), None)
            if hop not in hops and substitute is not None:
                index = next(i for i in reversed(range(len(hops))) if hops.count(hops[i]) > 1)
                selected[index] = substitute
    return selected


def print_level1(diagnostics, disable_thinking):
    supported = diagnostics["extra_body_supported"]
    flag = supported if disable_thinking else "not requested"
    print("Level 1 gateway", flush=True)
    for key, value in {
        "http_status": diagnostics["http_status"], "latency_ms": diagnostics["latency_ms"],
        "response_latency_ms": diagnostics.get("response_latency_ms"),
        "extra_body_supported": flag, "attempts": diagnostics["attempts"],
        "has_reasoning_content": bool((diagnostics["reasoning_content"] or "").strip()),
        "content_preview": repr((diagnostics["raw_content"] or "")[:160]),
    }.items():
        print(f"{key}={value}", flush=True)


def print_level2(summary):
    def pct(value):
        return "—" if value is None else f"{value:.2%}"

    markdown("Level 2 | Teacher and Retriever", ["Metric", "Value"], [
        ("Questions", summary["n"]),
        ("Protocol pass", pct(summary["protocol_pass_rate"])),
        ("Answered", pct(summary["answered_rate"])),
        ("reason_block_rate", f"{pct(summary['reason_block_rate'])} ({summary['reason_turns']}/{summary['num_turns']})"),
        ("HTTP 429 responses", summary["rate_limit_responses"]),
        ("EM", pct(summary["em_distribution"]["mean"])), ("Token F1", pct(summary["f1_distribution"]["mean"])),
        ("Mean/max turn tokens", f"{summary['turn_tokens']['mean']} / {summary['turn_tokens']['max']}"),
        ("Mean/max episode tokens", f"{summary['episode_tokens']['mean']} / {summary['episode_tokens']['max']}"),
        ("Episodes with reasoning_content", summary["has_reasoning_content"]["count"]),
        ("Episodes with reasoning copied into visible content", summary["reasoning_in_raw_content"]["count"]),
        ("Episodes with overlength truncation", summary["has_overlength_truncation"]["count"]),
        ("Mean question latency (s)", summary["mean_question_latency_sec"]),
        ("Retriever queries", summary["num_searches"]),
        ("Retriever cache hit", pct(summary["search_cache_hit_rate"])),
    ])


async def main(args):
    teacher = load_teacher_config(model=args.model, concurrency=args.concurrency)
    project = load_config(args.config)
    tokenizer = load_tokenizer(project, mock=False)
    rows = smoke_questions(read_questions(args.input), args.limit)
    if not rows:
        raise ValueError("No smoke questions in the selected input")
    async with OpenAICompatiblePolicyBackend(
        teacher, tokenizer, max_context_tokens=project["vllm"]["max_model_len"],
        max_tokens=project["vllm"]["max_new_tokens"],
    ) as backend:
        try:
            diagnostics = await backend.complete([{"role": "user", "content": "Reply with exactly: OK"}],
                                                 max_tokens=64)
        except GatewayError as exc:
            print_level1(exc.diagnostics, teacher.disable_thinking)
            raise
        print_level1(diagnostics, teacher.disable_thinking)
        harness = make_harness(project, tokenizer, backend)
        print(f"Level 2 sample hops: {[row['hops'] for row in rows]}", flush=True)
        semaphore = asyncio.Semaphore(teacher.concurrency)

        async def smoke_row(row):
            async with semaphore:
                start = perf_counter()
                result = await harness.run_episode(row["question"])
                return build_record(row, result, backend, tokenizer, perf_counter() - start)

        records = await asyncio.gather(*(smoke_row(row) for row in rows))
    output = args.output_dir / f"{model_slug(teacher.model)}_smoke.jsonl"
    write_jsonl(output, records)
    summary = summarize(records)
    print_level2(summary)
    print(f"Raw smoke trajectories: {output}", flush=True)
    if summary["termination_counts"].get("backend_error"):
        raise RuntimeError("Level 2 gateway requests failed. See the saved trajectories.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/phase3_smoke")
    parser.add_argument("--model")
    parser.add_argument("--concurrency", type=int)
    parser.add_argument("--limit", type=int, default=5)
    try:
        asyncio.run(main(parser.parse_args()))
    except (GatewayError, RuntimeError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
