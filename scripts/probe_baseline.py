"""Run zero-training protocol, QA, failure attribution, and exploration probes."""

import argparse
import asyncio
from collections import Counter, deque
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean
import sys
from tempfile import TemporaryDirectory

import httpx
import yaml

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from envs.harness import MockPolicyBackend, TwoAgentHarness
from envs.retriever import build_retriever
from envs.single_agent import SingleAgentHarness
from rewards.metrics import compute_em, compute_token_f1, has_alias
from scripts.prepare_data import write_jsonl
from train.rollout_engine import VLLMPolicyBackend

CATEGORIES = (
    "protocol_or_loop_fail", "retriever_miss", "searcher_extract_miss",
    "coordinator_credit_mismatch",
)
HOPS = (2, 3, 4)


def load_config(path):
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    model = ROOT / config["model_name_or_path"]
    if model.exists():
        config["model_name_or_path"] = str(model)
    return config


def load_tokenizer(config, mock):
    from transformers import AutoTokenizer

    model = config["model_name_or_path"]
    if mock and not Path(model).is_dir():
        from scripts.smoke_test import MockChatMLTokenizer, load_local_tokenizer
        return load_local_tokenizer(model) or MockChatMLTokenizer()
    return AutoTokenizer.from_pretrained(model, local_files_only=True)


def balanced_sample(rows, limit, seed):
    if not 0 < limit <= len(rows):
        raise ValueError(f"Requested {limit} questions from a split with {len(rows)} rows")
    rng = Random(seed)
    groups = {hop: [row for row in rows if row["hops"] == hop] for hop in HOPS}
    if sum(map(len, groups.values())) != len(rows):
        raise ValueError("Expected only 2/3/4-hop questions")
    for hop in HOPS:
        rng.shuffle(groups[hop])
        groups[hop] = deque(groups[hop])
    sample = []
    while len(sample) < limit:
        for hop in HOPS:
            if groups[hop]:
                sample.append(groups[hop].popleft())
            if len(sample) == limit:
                break
    return sample


def metrics(rows):
    return {
        "n": len(rows),
        "em": mean(row["em"] for row in rows) if rows else None,
        "token_f1": mean(row["f1"] for row in rows) if rows else None,
        "mean_total_gen_tokens": mean(row["result"].total_gen_tokens for row in rows) if rows else None,
        "mean_searches": mean(row["result"].num_searches for row in rows) if rows else None,
    }


def protocol_report(rows):
    results = [row["result"] for row in rows]
    reasons = Counter(result.termination_reason for result in results)
    errors = Counter(result.protocol_error_code for result in results if result.protocol_error_code)
    stops = Counter(str(event["stop_token_id"] or "missing")
                    for result in results for event in result.events if "output" in event)
    finished = [result for result in results if result.termination_reason == "answered"]
    return {
        "n": len(rows), "protocol_error_rate": reasons["protocol_error"] / len(rows),
        "unauthorized_role_rate": errors["unauthorized_action"] / len(rows),
        "delegation_limit_rate": reasons["delegation_limit"] / len(rows),
        "zero_search_rate": sum(result.num_searches == 0 for result in finished) / len(rows),
        "mean_delegations": mean(result.num_delegations for result in results),
        "mean_searches": mean(result.num_searches for result in results),
        "termination_counts": dict(reasons), "protocol_error_counts": dict(errors),
        "stop_token_counts": dict(stops),
    }


def comparison_report(g1, g2):
    return {
        label: {
            "overall": metrics(rows),
            "by_hops": {str(hop): metrics([row for row in rows if row["hops"] == hop]) for hop in HOPS},
        }
        for label, rows in (("G1", g1), ("G2", g2))
    }


def audit_report(rows):
    failures = []
    for row in rows:
        if row["em"]:
            continue
        result = row["result"]
        aliases = row["answer_aliases"]
        documents = [
            str(doc.get(field) or "") for doc in result.raw_docs for field in ("title", "content", "snippet")
        ]
        in_docs = has_alias(documents, aliases)
        reports = [sub.report_text for sub in result.searcher_trajectories if sub.report_text]
        in_reports = has_alias(reports, aliases)
        in_observation = has_alias(
            [event["observation"] for event in result.events if "observation" in event], aliases,
        )
        if result.termination_reason != "answered":
            category = CATEGORIES[0]
        elif not in_docs:
            category = CATEGORIES[1]
        elif not in_reports:
            category = CATEGORIES[2]
        else:
            category = CATEGORIES[3]
        failures.append({
            **{k: row[k] for k in ("id", "question", "hops", "answer", "answer_aliases", "em", "f1")},
            "category": category, "final_answer": result.final_answer,
            "termination_reason": result.termination_reason, "protocol_error_code": result.protocol_error_code,
            "num_delegations": result.num_delegations, "num_searches": result.num_searches,
            "total_gen_tokens": result.total_gen_tokens, "search_queries": result.search_queries,
            "alias_in_raw_docs": in_docs, "alias_in_observations": in_observation,
            "alias_in_reports": in_reports, "reports": reports, "events": result.events,
            "searcher_tasks": [
                {"delegation_idx": sub.delegation_idx, "delegation_text": sub.delegation_text,
                 "termination_reason": sub.termination_reason, "num_searches": len(sub.search_queries)}
                for sub in result.searcher_trajectories
            ],
        })
    counts = Counter(row["category"] for row in failures)
    report = {
        "n_g2": len(rows), "n_failures": len(failures),
        "categories": {name: {"count": counts[name], "share": counts[name] / len(failures) if failures else 0.0}
                       for name in CATEGORIES},
        "n_examples_written": min(20, len(failures)),
        "raw_docs_scope": "Top-K documents per search before prompt truncation",
        "match_rule": "SQuAD-normalized alias with contiguous whole-token matching",
    }
    return report, failures[:20]


def exploration_report(groups, k):
    questions = []
    for group in groups:
        wins = sum(row["em"] == 1.0 for row in group)
        questions.append({
            "id": group[0]["id"], "hops": group[0]["hops"], "wins": wins,
            "samples": [{"seed": row["seed"], "em": row["em"], "answer": row["result"].final_answer,
                         "termination_reason": row["result"].termination_reason} for row in group],
        })
    histogram = Counter(q["wins"] for q in questions)
    regions = {
        "k=0": histogram[0], "1<=k<=7": sum(histogram[n] for n in range(1, k)),
        "k=8": histogram[k],
    }
    return {
        "n_questions": len(questions), "k": k,
        "pass_at_1": sum(q["wins"] for q in questions) / (len(questions) * k),
        "pass_at_8": sum(q["wins"] > 0 for q in questions) / len(questions),
        "wins_histogram": {str(i): histogram[i] for i in range(k + 1)},
        "regions": {name: {"count": count, "share": count / len(questions)} for name, count in regions.items()},
        "questions": questions,
    }


def mock_backend(tokenizer, row, index, arm, trial):
    gold = row["answer"]
    if arm == "G1":
        turns = {"single_agent": [f"<search>evidence {index}</search>", f"<answer>{gold}</answer>"]}
    else:
        variant = index % 5
        if trial is not None:
            variant = 4 if (index % 3 == 2 or (index % 3 == 1 and trial % 2)) else 0
        if variant == 0:
            return MockPolicyBackend(tokenizer, {"coordinator": ["<search>out of role</search>"]})
        include_gold = variant in (2, 3, 4)
        report = gold if variant in (3, 4) else "no usable answer"
        answer = gold if variant == 4 else "intentionally incorrect mock answer"
        turns = {
            "coordinator": ["<delegate>Find supporting evidence.</delegate>", f"<answer>{answer}</answer>"],
            "searcher": [f"<search>{'evidence' if include_gold else 'missing'} {index}</search>",
                         f"<report>{report}</report>"],
        }
    return MockPolicyBackend(tokenizer, turns)


def mock_transport(questions):
    def response(request):
        mode, number = request.url.params["q"].split()
        answer = questions[int(number)]["answer"]
        snippet = f"Verified evidence gives {answer}." if mode == "evidence" else "No relevant fact."
        return httpx.Response(200, json={"results": [{"title": "Mock document", "content": snippet}]})
    return httpx.MockTransport(response)


def write_report(directory, filename, metadata, report):
    path = directory / filename
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({**metadata, **report}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def markdown(title, columns, rows):
    print(f"\n### {title}", flush=True)
    print("| " + " | ".join(columns) + " |")
    print("| " + " | ".join("---" for _ in columns) + " |")
    for row in rows:
        print("| " + " | ".join(f"{x:.4f}" if isinstance(x, float) else str(x) if x is not None else "—"
                               for x in row) + " |", flush=True)


def adapter_requests(paths):
    if not paths:
        return {}
    from vllm.lora.request import LoRARequest

    requests = {}
    for adapter_id, (role, path) in enumerate(paths.items(), 1):
        path = path.resolve()
        if not (path / "adapter_config.json").is_file() or not any(
            (path / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")
        ):
            raise ValueError(f"Missing PEFT adapter files for {role}: {path}")
        requests[role] = LoRARequest(role, adapter_id, str(path))
    return requests


async def run_probes(args):
    config = load_config(args.config)
    with args.split.open(encoding="utf-8") as source:
        questions = balanced_sample([json.loads(line) for line in source if line.strip()], args.limit, args.seed)
    mock = args.mode == "mock"
    paths = {role: path for role, path in (
        ("coordinator", args.coord_lora), ("searcher", args.search_lora)
    ) if path is not None}
    if mock and paths:
        raise ValueError("Role adapters require a real vLLM probe")
    lora = adapter_requests(paths)
    directory = args.output_dir or ROOT / "outputs/phase2_probes"
    if mock and args.output_dir is None:
        directory /= "mock"
    directory.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer(config, mock)
    by_id = {row["id"]: index for index, row in enumerate(questions)}
    metadata = {
        "mode": args.mode, "model": config["model_name_or_path"], "seed": args.seed,
        "split": str(args.split), "backend": "mock" if mock else "vllm",
        "sampling": {"temperature": 0.0, "top_p": 1.0},
        "harness": config["harness"],
        "retriever": {**config["retriever"], **({"backend": "mock_searxng"} if mock else {})},
        "vllm": config["vllm"], "few_shot": 2 if args.few_shot else 0,
        "lora_adapters": {role: request.lora_path for role, request in lora.items()},
        "sample_ids": list(by_id),
    }
    harness_settings = config["harness"]
    shared_budget = min(harness_settings["max_searches"],
                        harness_settings["max_delegations"] * harness_settings["max_searches_per_task"])
    limit = asyncio.Semaphore(config["vllm"]["max_num_seqs"])
    root_backend = None
    with (TemporaryDirectory(prefix="phase2-mock-") if mock else nullcontext()) as temporary:
        retrieval_config = config
        if mock:
            retrieval_config = {
                **config,
                "retriever": {**config["retriever"], "backend": "searxng"},
                "searxng": {**config["searxng"], "cache_db_path": Path(temporary) / "mock.sqlite",
                            "proxy": None, "transport": mock_transport(questions)},
            }
        retriever = build_retriever(retrieval_config, tokenizer)
        if not mock:
            root_backend = VLLMPolicyBackend.from_config(config, seed=args.seed, lora_requests=lora)

        async def evaluate(row, arm, trial=None):
            seed_material = f"{args.seed}/{arm}/{row['id']}/{trial}".encode("utf-8")
            seed = int.from_bytes(sha256(seed_material).digest()[:4], "big")
            temperature, top_p = (0.0, 1.0) if trial is None else (0.8, 0.95)
            if mock:
                backend = mock_backend(tokenizer, row, by_id[row["id"]], arm, trial)
            else:
                backend = root_backend.with_sampling(temperature=temperature, top_p=top_p, seed=seed)
            async with limit:
                if arm == "G1":
                    harness = SingleAgentHarness(
                        tokenizer, backend, retriever, max_searches=shared_budget, few_shot=args.few_shot,
                    )
                else:
                    harness = TwoAgentHarness(tokenizer, backend, retriever, few_shot=args.few_shot, **harness_settings)
                result = await harness.run_episode(row["question"])
            aliases = row["answer_aliases"]
            return {**row, "seed": seed, "result": result,
                    "em": compute_em(result.final_answer, aliases),
                    "f1": compute_token_f1(result.final_answer, aliases)}

        async def batch(label, calls):
            done = 0

            async def track(call):
                nonlocal done
                value = await call
                done += 1
                if done % 20 == 0 or done == len(calls):
                    print(f"{label} {done}/{len(calls)} episodes", flush=True)
                return value

            return await asyncio.gather(*(track(call) for call in calls))

        try:
            if args.mode != "probe4":
                g2 = await batch("G2 greedy", [evaluate(row, "G2") for row in questions])
                p1 = protocol_report(g2)
                write_report(directory, "probe1_protocol.json", metadata, p1)
                fields = ("protocol_error_rate", "unauthorized_role_rate", "delegation_limit_rate",
                          "zero_search_rate", "mean_delegations", "mean_searches")
                markdown("Probe 1 | G2 protocol", ["Metric", "Value"], [(field, p1[field]) for field in fields])

                g1 = await batch("G1 greedy", [evaluate(row, "G1") for row in questions])
                p2 = comparison_report(g1, g2)
                write_report(directory, "probe2_comparison.json", metadata, p2)
                markdown("Probe 2 | G1 vs G2", ["Group", "Hop", "N", "EM", "Token F1", "Gen tokens", "Searches"],
                         [(arm, hop, *stat.values()) for arm, group in p2.items()
                          for hop, stat in [("all", group["overall"]), *group["by_hops"].items()]])

                p3, examples = audit_report(g2)
                write_report(directory, "probe3_failure_audit.json", metadata, p3)
                write_jsonl(directory / "failure_audit.jsonl", examples)
                markdown("Probe 3 | G2 failure attribution", ["Category", "Count", "Share"],
                         [(name, stat["count"], stat["share"]) for name, stat in p3["categories"].items()])

            if args.mode != "probe1_2":
                subset = balanced_sample(questions, min(30, len(questions)), args.seed + 1)
                k = 8
                samples = await batch("G2 sampling", [evaluate(row, "G2", trial) for row in subset for trial in range(k)])
                p4 = exploration_report([samples[i:i+k] for i in range(0, len(samples), k)], k)
                write_report(directory, "probe4_exploration.json",
                             {**metadata, "sampling": {"temperature": 0.8, "top_p": 0.95},
                              "sample_ids": [row["id"] for row in subset]}, p4)
                markdown("Probe 4 | G2 exploration", ["Metric", "Value", "Questions"],
                         [("Pass@1", p4["pass_at_1"], len(subset)), ("Pass@8", p4["pass_at_8"], len(subset)),
                          *((name, val["share"], val["count"]) for name, val in p4["regions"].items())])
        finally:
            if root_backend is not None:
                root_backend.shutdown()
    print(f"Reports written to {directory}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/base_qwen3_8b.yaml")
    parser.add_argument("--split", type=Path, default=ROOT / "data/splits/split_d_eval.jsonl")
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=("mock", "probe1_2", "probe4", "all"), default="all")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--coord-lora", type=Path)
    parser.add_argument("--search-lora", type=Path)
    parser.add_argument("--few-shot", action=argparse.BooleanOptionalAction, default=True)
    asyncio.run(run_probes(parser.parse_args()))
