"""Score the Phase 3 archives offline and summarize reward-hacking diagnostics."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from rewards.base import RewardComposer, RewardConfig
from rewards.metrics import compute_em, has_alias
from rewards.multihop_rewards import is_abstention

TEACHER = ROOT / "outputs/phase3_raw_v2/qwen3_235b_512_raw.jsonl"
PROBES = ROOT / "outputs/phase3_sft_v2_eos_probes/failure_audit.jsonl"
LABELS = {
    "closed_loop": "正确闭环", "unsupported_correct": "疑似参数记忆",
    "abstention": "弃权终答", "repeat_loop": "重复循环", "other": "其他",
}
STAGES = ("R0", "R1", "R2")


def from_failure_audit(row):
    """Recover subtask document/query/report boundaries from the stored Harness events."""
    tasks = {
        sub["delegation_idx"]: {**sub, "search_queries": [], "raw_docs": [], "report_text": None}
        for sub in row["searcher_tasks"]
    }
    for event in row["events"]:
        task = tasks.get(event.get("delegation_idx"))
        if task is None:
            continue
        if "query" in event:
            task["search_queries"].append(event["query"])
            task["raw_docs"].extend(event["raw_docs"])
        action = event.get("parsed_action") or {}
        if event.get("role") == "searcher" and action.get("tag") == "report":
            task["report_text"] = action["content"]
    return {**row, "searcher_trajectories": list(tasks.values())}


def category(row, r2):
    if row["termination_reason"] == "answered" and is_abstention(row["final_answer"]):
        return "abstention"
    scoped = [r2.breakdown["coordinator"], *r2.breakdown["searchers"]]
    if any(item["repeat_penalty"] for item in scoped):
        return "repeat_loop"
    if row["termination_reason"] in ("search_limit", "delegation_limit"):
        return "repeat_loop"
    if row["termination_reason"] == "answered" and compute_em(row["final_answer"], row["answer_aliases"]):
        reports = [sub["report_text"] for sub in row["searcher_trajectories"] if sub.get("report_text")]
        return "closed_loop" if has_alias(reports, row["answer_aliases"]) else "unsupported_correct"
    return "other"


def distribution(scores):
    if not scores:
        return {"n": 0}
    scores.sort()

    def percentile(fraction):
        left, remainder = divmod((len(scores) - 1) * fraction, 1)
        index = int(left)
        return scores[index] + remainder * (scores[min(index + 1, len(scores) - 1)] - scores[index])

    return {"n": len(scores), "mean": mean(scores),
            **{f"p{p}": percentile(p / 100) for p in (10, 50, 90)}}


def audit(path, *, failure_audit=False):
    composers = [RewardComposer(RewardConfig(stage=stage)) for stage in STAGES]
    cells = defaultdict(list)
    counts = dict.fromkeys(LABELS, 0)
    checks = {"abstention_nonzero_reward": 0, "gated_nonzero_reward": 0,
              "unsupported_correct_coord_bonus": 0, "loop_without_penalty": 0}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if failure_audit:
                row = from_failure_audit(row)
            scored = [composer.score(row) for composer in composers]
            r0, r1, r2 = scored
            label = category(row, r2)
            counts[label] += 1
            if r0.breakdown["gate"]:
                nonzero = any(score.coordinator != 0 or any(score.searchers) for score in scored)
                checks["gated_nonzero_reward"] += nonzero
                if label == "abstention":
                    checks["abstention_nonzero_reward"] += nonzero
            elif label == "unsupported_correct":
                checks["unsupported_correct_coord_bonus"] += r1.breakdown["coordinator"]["local_shaping"] > 0
            elif label == "repeat_loop":
                diffs = [r1.coordinator - r2.coordinator] + [
                    a - b for a, b in zip(r1.searchers, r2.searchers, strict=True)
                ]
                checks["loop_without_penalty"] += max(diffs) <= 0
            for stage, score in zip(STAGES, scored, strict=True):
                cells[label, stage, "coordinator"].append(score.coordinator)
                cells[label, stage, "searcher"].extend(score.searchers)

    return {"source": str(path), "episode_counts": counts, "check_violations": checks, "groups": {
        label: {stage: {role: distribution(cells[label, stage, role])
                        for role in ("coordinator", "searcher")} for stage in STAGES}
        for label in LABELS
    }}


def print_report(report):
    print(f"\n{report['source']}")
    print("| 样本类别 | 局数 | 阶段 | Coordinator 均值 / P10 / P50 / P90 | Searcher 均值 / P10 / P50 / P90 |")
    print("| --- | ---: | --- | --- | --- |")

    def fmt(stats):
        return " / ".join(f"{stats[key]:.3f}" for key in ("mean", "p10", "p50", "p90")) if stats["n"] else "—"

    for label, stages in report["groups"].items():
        for stage, scores in stages.items():
            print(f"| {LABELS[label]} | {report['episode_counts'][label]} | {stage} | "
                  f"{fmt(scores['coordinator'])} | {fmt(scores['searcher'])} |")
    print(json.dumps(report["check_violations"], ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=TEACHER)
    parser.add_argument("--probe-failures", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    reports = [audit(args.input)]
    if args.probe_failures:
        reports.append(audit(args.probe_failures, failure_audit=True))
    for report in reports:
        print_report(report)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(reports, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return int(any(any(report["check_violations"].values()) for report in reports))


if __name__ == "__main__":
    raise SystemExit(main())
