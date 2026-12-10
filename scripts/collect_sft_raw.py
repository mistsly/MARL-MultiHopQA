"""Collect and resume raw teacher rollouts without filtering any outcomes."""

import argparse
import asyncio
from collections import Counter
from dataclasses import asdict
import json
from math import ceil
import os
from pathlib import Path
import re
from statistics import mean
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

from filelock import FileLock

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from envs.harness import TwoAgentHarness
from envs.openai_backend import OpenAICompatiblePolicyBackend
from envs.protocol import TEACHER_SYSTEM_PROMPTS, has_reason_block
from envs.retriever import build_retriever
from envs.teacher_config import load_teacher_config
from rewards.metrics import compute_answer_score, compute_em, compute_token_f1, has_alias
from scripts.probe_baseline import load_config, load_tokenizer

DEFAULT_CONFIG = ROOT / "configs/base_qwen3_8b.yaml"
DEFAULT_INPUT = ROOT / "data/splits/split_a_sft.jsonl"
TRAJECTORY_SCHEMA_VERSION = 2
REASON_PROTOCOL = "reason-v1"
INSUFFICIENT = re.compile(
    r"\b(?:insufficient(?:\s+\w+){0,2}|not enough|could(?:\s+not|n't) find|"
    r"did(?:\s+not|n't) find|no (?:relevant |usable |reliable )?(?:evidence|results|information)|"
    r"not found|unable to (?:find|verify|confirm)|could(?:\s+not|n't) (?:verify|confirm))\b"
    r"|未找到|未查到|没有找到|证据不足|信息不足|无法确认|无法核实|无相关",
    re.IGNORECASE,
)


def model_slug(model):
    return re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_") or "teacher"


def trajectory_record(trajectory, tokenizer):
    data = asdict(trajectory)
    data["chatml_context"] = tokenizer.decode(
        trajectory.input_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False,
    )
    return data


def build_record(row, episode, backend, tokenizer, latency_sec):
    turns = []
    for event in episode.events:
        if "role" in event:
            gateway = event.get("gateway") or {}
            turns.append({
                "role": event["role"], "raw_content": event["output"],
                "reasoning_content": None, **gateway,
                "parsed_action": event["parsed_action"], "raw_docs": [],
                "qwen_generated_tokens": event["generated_tokens"],
                "effective_finish_reason": event["finish_reason"],
                "delegation_idx": event.get("delegation_idx"),
            })
        elif "query" in event:
            turns[-1]["search"] = {k: event[k] for k in ("query", "observation", "cache_hit")}
            turns[-1]["raw_docs"] = event["raw_docs"]

    aliases = row["answer_aliases"]
    answer = episode.final_answer
    subtrajectories = episode.searcher_trajectories
    coord_tokens = len(episode.coordinator_trajectory.input_ids)
    search_tokens = sum(len(sub.trajectory.input_ids) for sub in subtrajectories)
    gen_counts = [turn.get("raw_qwen_tokens", turn["qwen_generated_tokens"]) for turn in turns]
    thinking = [turn for turn in turns if (turn["reasoning_content"] or "").strip()]
    return {
        "question_id": row["id"], **{key: row[key] for key in ("question", "answer", "answer_aliases", "hops")},
        "trajectory_schema_version": TRAJECTORY_SCHEMA_VERSION, "reason_protocol": REASON_PROTOCOL,
        "teacher_model": backend.config.model, "temperature": backend.temperature,
        "termination_reason": episode.termination_reason, "protocol_error_code": episode.protocol_error_code,
        "final_answer": answer, "em": compute_em(answer, aliases),
        "token_f1": compute_token_f1(answer, aliases), "answer_score": compute_answer_score(answer, aliases),
        "num_delegations": episode.num_delegations, "num_searches": episode.num_searches,
        "search_queries": episode.search_queries, "coord_total_tokens": coord_tokens,
        "search_total_tokens": search_tokens, "total_tokens": coord_tokens + search_tokens,
        "total_generated_tokens": episode.total_gen_tokens, "max_turn_tokens": max(gen_counts, default=0),
        "latency_sec": round(latency_sec, 3),
        "has_reasoning_content": bool(thinking),
        "reasoning_in_raw_content": any(t["reasoning_content"].strip() in (t["raw_content"] or "") for t in thinking),
        "has_overlength_truncation": any(t["effective_finish_reason"] == "length" for t in turns),
        "answer_in_raw_docs": has_alias((str(doc.get(key) or "") for doc in episode.raw_docs
                                        for key in ("title", "content", "snippet")), aliases),
        "answer_in_reports": has_alias([sub.report_text for sub in subtrajectories if sub.report_text], aliases),
        "has_retry_pattern": any(INSUFFICIENT.search(sub.report_text or "") for sub in subtrajectories[:-1]),
        "search_cache_hits": sum(t.get("search", {}).get("cache_hit", False) for t in turns),
        "turns": turns,
        "coordinator_trajectory": trajectory_record(episode.coordinator_trajectory, tokenizer),
        "searcher_trajectories": [
            {"delegation_idx": sub.delegation_idx, "delegation_text": sub.delegation_text,
             "trajectory": trajectory_record(sub.trajectory, tokenizer),
             "search_queries": sub.search_queries, "raw_docs": sub.raw_docs,
             "report_text": sub.report_text, "termination_reason": sub.termination_reason}
            for sub in subtrajectories
        ],
    }


def load_existing(stream, model):
    """Recover only a partial final record from an interrupted append."""
    existing = {}
    while True:
        offset = stream.tell()
        line = stream.readline()
        if not line:
            break
        ended = line.endswith(b"\n")
        try:
            record = json.loads(line)
        except (ValueError, UnicodeError) as exc:
            if ended:
                raise ValueError(f"Invalid JSONL record at byte {offset}") from exc
            stream.seek(offset)
            stream.truncate()
            stream.flush()
            os.fsync(stream.fileno())
            print(f"Recovered incomplete final record at byte {offset}", flush=True)
            break
        if record.get("trajectory_schema_version") != TRAJECTORY_SCHEMA_VERSION:
            raise ValueError("Output uses another trajectory schema. Choose a separate --output.")
        if record.get("reason_protocol") != REASON_PROTOCOL:
            raise ValueError("Output uses the earlier reasoning protocol. Choose a separate --output.")
        question_id = record["question_id"]
        if question_id in existing:
            raise ValueError(f"Duplicate question_id in output: {question_id}")
        if record["teacher_model"] != model:
            raise ValueError("Output already contains another teacher model. Choose a separate --output.")
        existing[question_id] = record
        if not ended:
            stream.write(b"\n")
            stream.flush()
            os.fsync(stream.fileno())
            break
    return existing


def read_questions(path, limit=None):
    with path.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    if limit is not None and limit < 1:
        raise ValueError("--limit must be positive")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Input contains duplicate question IDs")
    return rows[:limit]


def distribution(values):
    values = sorted(values)
    if not values:
        return {"mean": None, "p50": None, "p90": None, "max": None}
    return {"mean": mean(values), "p50": values[ceil(len(values) * .5) - 1],
            "p90": values[ceil(len(values) * .9) - 1], "max": values[-1]}


def summarize(records):
    rows = list(records)
    n = len(rows)
    counts = Counter(row["termination_reason"] for row in rows)
    searches = sum(row["num_searches"] for row in rows)
    by_hops = {str(hop): [row["em"] for row in rows if row["hops"] == hop] for hop in (2, 3, 4)}
    blocked = ("protocol_error", "backend_error")
    turns = [turn for row in rows for turn in row["turns"]]
    turn_tokens = [t.get("raw_qwen_tokens", t["qwen_generated_tokens"]) for t in turns
                   if t.get("raw_content") or t["qwen_generated_tokens"]]
    reason_turns = sum(has_reason_block(turn.get("raw_content")) for turn in turns)
    summary = {
        "n": n, "termination_counts": dict(counts),
        "protocol_pass_rate": (n - sum(counts[reason] for reason in blocked)) / n if n else None,
        "answered_rate": counts["answered"] / n if n else None,
        "reason_turns": reason_turns, "num_turns": len(turns),
        "reason_block_rate": reason_turns / len(turns) if turns else None,
        "rate_limit_responses": sum(turn.get("rate_limit_responses", 0) for turn in turns),
        "em_distribution": {**distribution(row["em"] for row in rows),
                            "correct": sum(row["em"] == 1 for row in rows),
                            "incorrect": sum(row["em"] == 0 for row in rows)},
        "f1_distribution": distribution(row["token_f1"] for row in rows),
        "em_by_hops": {hop: {"n": len(values), "em": mean(values) if values else None}
                       for hop, values in by_hops.items()},
        "turn_tokens": distribution(turn_tokens),
        "episode_tokens": distribution(row["total_tokens"] for row in rows),
        "mean_question_latency_sec": mean(row["latency_sec"] for row in rows) if n else None,
        "search_cache_hit_rate": sum(row["search_cache_hits"] for row in rows) / searches if searches else None,
        "num_searches": searches,
    }
    for label in ("answer_in_raw_docs", "answer_in_reports", "has_retry_pattern",
                  "has_reasoning_content", "reasoning_in_raw_content", "has_overlength_truncation"):
        count = sum(row[label] for row in rows)
        summary[label] = {"count": count, "rate": count / n if n else None}
    return summary


def write_summary(path, summary):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        candidate = Path(stream.name)
        try:
            json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.close()
            candidate.replace(path)
        finally:
            candidate.unlink(missing_ok=True)


async def collect(harness, tokenizer, backend, rows, output, *, resume=True):
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + ".lock", timeout=0):
        fd = os.open(output, os.O_RDWR | os.O_CREAT | (0 if resume else os.O_EXCL), 0o600)
        with os.fdopen(fd, "r+b") as stream:
            existing = load_existing(stream, backend.config.model)
            remaining = iter([row for row in rows if row["id"] not in existing])
            skipped = sum(row["id"] in existing for row in rows)
            print(f"Resume skipped={skipped}; queued={len(rows) - skipped}; existing={len(existing)}", flush=True)

            async def worker():
                for row in remaining:
                    start = perf_counter()
                    episode = await harness.run_episode(row["question"])
                    record = build_record(row, episode, backend, tokenizer, perf_counter() - start)
                    stream.write((json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
                    stream.flush()
                    os.fsync(stream.fileno())
                    existing[row["id"]] = record
                    print(f"{row['id']}: {record['termination_reason']} (saved {len(existing)})", flush=True)

            async with asyncio.TaskGroup() as tasks:
                for _ in range(min(backend.config.concurrency, len(rows) - skipped)):
                    tasks.create_task(worker())
        summary = summarize(existing.values())
        summary.update(teacher_model=backend.config.model, skipped=skipped, added=len(rows) - skipped)
        write_summary(output.with_suffix(".summary.json"), summary)
    return summary


def make_harness(project, tokenizer, backend):
    search = build_retriever(project, tokenizer)
    return TwoAgentHarness(tokenizer, backend, search, **project["harness"],
                           few_shot=True, system_prompts=TEACHER_SYSTEM_PROMPTS)


async def main(args):
    teacher = load_teacher_config(model=args.model, concurrency=args.concurrency)
    project = load_config(args.config)
    tokenizer = load_tokenizer(project, mock=False)
    rows = read_questions(args.input, args.limit)
    slug = "qwen3_235b" if teacher.model == "Qwen3-235B-A22B" else model_slug(teacher.model)
    output = args.output or ROOT / f"outputs/phase3_raw/{slug}_raw.jsonl"
    async with OpenAICompatiblePolicyBackend(
        teacher, tokenizer, temperature=args.temperature,
        max_context_tokens=project["vllm"]["max_model_len"], max_tokens=project["vllm"]["max_new_tokens"],
    ) as backend:
        summary = await collect(make_harness(project, tokenizer, backend), tokenizer, backend, rows,
                                output, resume=args.resume)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"Raw rollouts: {output}\nSummary: {output.with_suffix('.summary.json')}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--concurrency", type=int)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True,
                        help="Resume an existing output; --no-resume requires a new output path.")
    parser.add_argument("--temperature", type=float, default=0.2)
    args = parser.parse_args()
    try:
        if not 0 <= args.temperature <= 2:
            raise ValueError("--temperature must be between 0 and 2")
        asyncio.run(main(args))
    except (ValueError, OSError) as exc:
        parser.exit(2, f"{exc}\n")
