"""Filter schema-v2 teacher rollouts and export role-specific zero-shot SFT data."""

import argparse
from collections import Counter, defaultdict
import json
from math import floor
from pathlib import Path
from random import Random
import re
import sys
from unicodedata import normalize

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from envs.harness import EOS_TOKEN, IM_END, IM_START, ChatML, redact_question
from envs.protocol import ProtocolError, SYSTEM_PROMPTS, delegation_budget, has_reason_block, parse_action, search_budget
from scripts.collect_sft_raw import DEFAULT_CONFIG, INSUFFICIENT, write_summary
from scripts.prepare_data import write_jsonl
from scripts.probe_baseline import load_config, load_tokenizer

DEFAULT_INPUT = ROOT / "outputs/phase3_raw_v2/qwen3_235b_raw.jsonl"
DEFAULT_OUTPUT = ROOT / "outputs/phase3_sft"
ABSTENTION = re.compile(
    r"^(?:unknown(?:[.!?]|$)|insufficient\b|not enough\b|no (?:evidence|information)\b|"
    r"(?:i )?(?:do not|don't) know\b|(?:i )?(?:cannot|can't|could not|couldn't|unable to) "
    r"(?:answer|determine|verify|identify)\b)", re.IGNORECASE
)
MISS = re.compile(
    r"\b(?:could|can) not be (?:determined|verified|identified|found)\b|"
    r"\b(?:does|do|did) not (?:mention|contain|provide|identify|confirm|state|specify)\b|"
    r"\b(?:no (?:available|specific|relevant) information|(?:information|evidence) is unavailable)\b",
    re.IGNORECASE,
)
DOC_CITATION = re.compile(r"\[Doc\s+(\d+)\]", re.IGNORECASE)
GENERAL_KNOWLEDGE = re.compile(r"\bgeneral\s+knowledge\b", re.IGNORECASE)
BUDGET = re.compile(r"\[Budget: (\d+) (?:delegations|searches) left[^\n]*\]")


def global_rejection(row):
    if row["termination_reason"] != "answered":
        return "not_answered"
    if row.get("protocol_error_code") or any(
        t.get("effective_finish_reason") in {"protocol_error", "backend_error"} or t.get("gateway_error")
        for t in row["turns"]
    ) or any(sub["termination_reason"] in {"protocol_error", "backend_error"}
             for sub in row["searcher_trajectories"]):
        return "protocol_or_backend_error"
    if row["has_overlength_truncation"] or any(
        t.get("effective_finish_reason") == "length" or t.get("finish_reason") == "length"
        or t.get("local_context_limit")
        for t in row["turns"]
    ):
        return "overlength"
    if not row["turns"] or any(not has_reason_block(t.get("raw_content")) for t in row["turns"]):
        return "missing_reason"


def coordinator_rejection(row):
    answer = (row.get("final_answer") or "").strip()
    if not answer or ABSTENTION.search(answer):
        return "abstention"
    if row["em"] != 1.0 and row["token_f1"] < 0.5:
        return "answer_score_below_threshold"
    if row["answer_in_reports"] is not True:
        return "answer_not_in_reports"
    tasks = [" ".join(sub["delegation_text"].casefold().split()) for sub in row["searcher_trajectories"]]
    if any(left == right for left, right in zip(tasks, tasks[1:])):
        return "consecutive_repeated_delegation"


def searcher_quality(sub, turns):
    if sub["termination_reason"] != "reported":
        return "not_reported", False
    if not turns or any(not has_reason_block(t.get("raw_content")) for t in turns):
        return "missing_reason", False
    queries = sub["search_queries"]
    if len(set(queries)) != len(queries):
        return "repeated_query", False
    if any(GENERAL_KNOWLEDGE.search(turn["raw_content"]) for turn in turns):
        return "general_knowledge", False
    report = sub["report_text"] or ""
    docs = {doc["doc_id"] for doc in sub["raw_docs"]}
    citations = {int(citation) for citation in DOC_CITATION.findall(report)}
    if not citations.issubset(docs):
        return "invalid_doc_citation", False
    miss = bool(INSUFFICIENT.search(report) or MISS.search(report) or ABSTENTION.search(report))
    if not docs and not miss:
        return "unsupported_report_without_docs", False
    return None, miss


def archived_turns(context, count):
    """Take the runtime suffix by action count and verify full ChatML framing."""
    empty, *frames = context.split(IM_START)
    if empty or len(frames) < 1 + 2 * count:
        raise ValueError("Archived ChatML has too few messages")
    messages = []
    for frame in frames:
        speaker, sep, text = frame.partition("\n")
        if not sep:
            raise ValueError("Malformed archived ChatML frame")
        stops = (EOS_TOKEN, IM_END) if speaker == "assistant" else (IM_END,)
        matched = next((stop for stop in stops if text.endswith(stop + "\n")), None)
        if matched is None:
            raise ValueError("Malformed archived ChatML frame")
        body = text[:-len(matched + "\n")]
        if IM_END in body or EOS_TOKEN in body:
            raise ValueError("Malformed archived ChatML frame")
        messages.append((speaker, body))
    if messages[0][0] != "system" or [r for r, _ in messages[1:]] != ["user", "assistant"] * ((len(messages) - 1) // 2):
        raise ValueError("Archived messages must alternate after a system message")
    return messages[-2 * count:]


def expected_observations(row, turns, sub):
    if sub is None:
        reports = {task["delegation_idx"]: task["report_text"] for task in row["searcher_trajectories"]}
        return [f"Question: {row['question']}"] + [
            f"Searcher report: {reports[turn['delegation_idx']]}" for turn in turns[:-1]
        ]
    return [f"Task: {sub['delegation_text']}"] + [
        "Search observation:\n" + redact_question(turn["search"]["observation"], row["question"])
        for turn in turns[:-1]
    ]


def rebuild(chat, row, turns, *, sub=None):
    role = "searcher" if sub is not None else "coordinator"
    archived = sub["trajectory"] if sub is not None else row["coordinator_trajectory"]
    messages = archived_turns(archived["chatml_context"], len(turns))
    observations = expected_observations(row, turns, sub)
    expected_ids, expected_mask = [], []
    for index, (turn, observation) in enumerate(zip(turns, observations, strict=True)):
        user_text = messages[2 * index][1]
        assistant = messages[2 * index + 1][1]
        prefix, _, budget = user_text.rpartition("\n")
        match = BUDGET.fullmatch(budget)
        budget_formatter = delegation_budget if sub is None else lambda n: search_budget(n, for_task=True)
        expected_observation = normalize("NFC", observation.replace("<|", "<\u200b|"))
        if normalize("NFC", prefix) != expected_observation or not match or budget != budget_formatter(int(match[1])):
            raise ValueError("Archived runtime observation or budget disagrees with rollout events")
        raw = turn["raw_content"].rstrip()
        while raw.endswith(IM_END) or raw.endswith(EOS_TOKEN):
            raw = raw[:-len(IM_END if raw.endswith(IM_END) else EOS_TOKEN)].rstrip()
        if normalize("NFC", assistant.rstrip()) != normalize("NFC", raw.replace("<|", "<\u200b|")):
            raise ValueError("Archived assistant message disagrees with recorded generation")
        action = parse_action(role, assistant)
        expected_tag = ("answer" if sub is None else "report") if index == len(turns) - 1 else (
            "delegate" if sub is None else "search")
        if action.tag != expected_tag or turn["parsed_action"] != {"tag": action.tag, "content": action.content}:
            raise ValueError("Archived assistant action disagrees with rollout events")
        if index == 0:
            trajectory = chat.start(role, SYSTEM_PROMPTS[role], user_text)
        else:
            chat.user_message(trajectory, user_text)
        chat.replay_assistant(trajectory, assistant)

        # Independently assemble the expected alternating frame layout, including the
        # assistant prefix/newline as context, and the terminal im_end as supervision.
        system = f"{IM_START}system\n{SYSTEM_PROMPTS[role]}{IM_END}\n" if index == 0 else ""
        user = f"{IM_START}user\n{user_text}{IM_END}\n"
        prefix_ids = chat._encode(system + user + IM_START + "assistant\n")
        assistant_text = assistant.replace("<|", "<\u200b|")
        assistant_ids = chat._encode(assistant_text) + [chat.turn_stop]
        newline_ids = chat._encode("\n")
        expected_ids.extend(prefix_ids + assistant_ids + newline_ids)
        expected_mask.extend([0] * len(prefix_ids) + [1] * len(assistant_ids) + [0] * len(newline_ids))

    if trajectory.input_ids != expected_ids or trajectory.loss_mask != expected_mask:
        raise ValueError("Unexpected token boundaries or non-assistant loss positions")
    if not all(trajectory.input_ids[end - 1] == chat.turn_stop for _, end in trajectory.turn_spans):
        raise ValueError("Assistant turn is missing its supervised turn stop")
    if sub is not None and row["question"] in chat.tokenizer.decode(trajectory.input_ids, skip_special_tokens=False):
        raise ValueError("Global question appears in replayed Searcher context")
    return {
        "question_id": row["question_id"], "role": role, "hops": row["hops"],
        "input_ids": trajectory.input_ids, "loss_mask": trajectory.loss_mask, "turn_spans": trajectory.turn_spans,
        **({"has_retry_pattern": row["has_retry_pattern"]} if sub is None
           else {"delegation_idx": sub["delegation_idx"]}),
    }


def export_dataset(rows, tokenizer, *, max_length, max_empty_fraction=0.2, seed=42):
    if not 0 <= max_empty_fraction <= 0.2:
        raise ValueError("Searcher empty fraction must be between 0 and 0.2")
    chat = ChatML(tokenizer, None, few_shot=False)
    global_counts, coord_counts, search_counts = Counter(), Counter(), Counter()
    coord, grounded, misses = [], [], []
    total_subs = sum(len(row["searcher_trajectories"]) for row in rows)

    for row in rows:
        if row.get("trajectory_schema_version") != 2:
            raise ValueError("SFT input must use trajectory_schema_version 2")
        rejected = global_rejection(row)
        if rejected:
            global_counts[rejected] += 1
            search_counts["parent_episode_filtered"] += len(row["searcher_trajectories"])
            continue
        global_counts["passed"] += 1
        by_task = defaultdict(list)
        coord_turns = []
        for turn in row["turns"]:
            if turn["role"] == "coordinator":
                coord_turns.append(turn)
            else:
                by_task[turn["delegation_idx"]].append(turn)

        def emit(turns, counts, sub=None):
            try:
                sample = rebuild(chat, row, turns, sub=sub)
            except (KeyError, TypeError, ValueError, ProtocolError) as exc:
                raise ValueError(f"{row['question_id']}: invalid replay for "
                                 f"{'Coordinator' if sub is None else sub['delegation_idx']}: {exc}") from exc
            if len(sample["input_ids"]) > max_length:
                counts["over_context_length"] += 1
                return None
            return sample

        rejected = coordinator_rejection(row)
        if rejected:
            coord_counts[rejected] += 1
        elif (sample := emit(coord_turns, coord_counts)) is not None:
            coord.append(sample)
        for sub in row["searcher_trajectories"]:
            turns = by_task[sub["delegation_idx"]]
            rejected, miss = searcher_quality(sub, turns)
            if rejected:
                search_counts[rejected] += 1
            elif (sample := emit(turns, search_counts, sub)) is not None:
                sample["honest_empty_report"] = miss
                (misses if miss else grounded).append(sample)

    allowed = min(len(misses), floor(len(grounded) * max_empty_fraction / (1 - max_empty_fraction)))
    kept_misses = Random(seed).sample(misses, allowed)
    search = grounded + kept_misses
    Random(seed).shuffle(search)
    search_counts["empty_report_cap"] = len(misses) - allowed
    recovery = sum(row["has_retry_pattern"] for row in coord)

    def funnel(total, accepted, rejections):
        remaining = total
        stages = []
        for name, count in rejections:
            remaining -= count
            stages.append({"stage": name, "rejected": count, "remaining": remaining,
                           "pass_rate": remaining / (remaining + count) if remaining + count else None})
        assert remaining == accepted
        return {"input": total, "accepted": accepted, "pass_rate": accepted / total if total else None,
                "stages": stages}

    summary = {
        "global": funnel(len(rows), global_counts["passed"], [
            (key, global_counts[key]) for key in (
                "not_answered", "protocol_or_backend_error", "overlength", "missing_reason")]),
        "coordinator": {
            **funnel(global_counts["passed"], len(coord), [
                (key, coord_counts[key]) for key in (
                    "abstention", "answer_score_below_threshold", "answer_not_in_reports",
                    "consecutive_repeated_delegation", "over_context_length")]),
            "retry_recovery_count": recovery, "retry_recovery_rate": recovery / len(coord) if coord else None,
        },
        "searcher": {
            **funnel(total_subs, len(search), [
                (key, search_counts[key]) for key in (
                    "parent_episode_filtered", "not_reported", "missing_reason", "repeated_query",
                    "general_knowledge", "invalid_doc_citation", "unsupported_report_without_docs",
                    "over_context_length", "empty_report_cap")]),
            "honest_empty_candidates": len(misses), "honest_empty_retained": allowed,
            "honest_empty_rate": allowed / len(search) if search else None,
        },
        "mask_validation": {
            "checked": len(coord) + len(search), "failed": 0,
            "supervised_tokens": sum(sum(sample["loss_mask"]) for sample in coord + search),
        },
    }
    return coord, search, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--max-empty-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    config = load_config(args.config)
    with args.input.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    coord, search, summary = export_dataset(
        rows, load_tokenizer(config, mock=False), max_length=config["vllm"]["max_model_len"],
        max_empty_fraction=args.max_empty_fraction, seed=args.seed,
    )
    write_jsonl(args.output_dir / "coord_sft.jsonl", coord)
    write_jsonl(args.output_dir / "search_sft.jsonl", search)
    summary["source"] = str(args.input)
    write_summary(args.output_dir / "sft_funnel_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
