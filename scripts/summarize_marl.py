"""Compare multiple MARL DAPO runs from metrics.jsonl and optionally plot training curves."""

import argparse
import json
from pathlib import Path


def load_metrics(run_dir: Path):
    path = run_dir / "metrics.jsonl" if run_dir.is_dir() else run_dir
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def fmt(value, pct=False, digits=3):
    if value is None:
        return "—"
    return f"{value:.1%}" if pct else f"{value:.{digits}f}"


def summarize_run(name: str, rows: list[dict]):
    evals = [r for r in rows if r.get("eval_em") is not None]
    best_eval = max(evals, key=lambda r: r["eval_em"]) if evals else {}
    last = rows[-1] if rows else {}
    active = [r for r in rows if not r.get("step_skipped")]
    last_active = active[-1] if active else last
    return {
        "run": name,
        "steps": len(rows),
        "best_eval_em": best_eval.get("eval_em"),
        "best_eval_f1": best_eval.get("eval_token_f1"),
        "best_step": best_eval.get("step"),
        "em_2h": best_eval.get("eval_em_2hop"),
        "em_3h": best_eval.get("eval_em_3hop"),
        "em_4h": best_eval.get("eval_em_4hop"),
        "coord_ent": last_active.get("coord_entropy", last_active.get("entropy")),
        "search_ent": last_active.get("search_entropy"),
        "kl_sft": last_active.get("kl_sft"),
        "searches": last_active.get("mean_searches"),
        "rep_q": last_active.get("repeat_query_rate"),
        "peak_vram": max((r.get("peak_vram_gib") or 0.0) for r in rows) if rows else None,
        "max_lp_diff": max((r.get("logprob_diff_vllm_pt") or 0.0) for r in active) if active else None,
    }


def print_table(summaries):
    headers = [
        "Run", "Steps", "Best Eval EM", "Best Eval F1", "2h/3h/4h EM",
        "Coord/Search Ent", "KL(SFT)", "Searches", "RepQ%", "Peak GiB", "Max ΔLP",
    ]
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join("---" for _ in headers) + " |")
    for s in summaries:
        hops = f"{fmt(s['em_2h'], True)}/{fmt(s['em_3h'], True)}/{fmt(s['em_4h'], True)}"
        ents = f"{fmt(s['coord_ent'], False, 2)}/{fmt(s['search_ent'], False, 2)}"
        row = [
            s["run"], str(s["steps"]),
            f"{fmt(s['best_eval_em'], True)} (s{s['best_step'] or '—'})",
            fmt(s["best_eval_f1"], True), hops, ents,
            fmt(s["kl_sft"], False, 4), fmt(s["searches"], False, 2),
            fmt(s["rep_q"], True), fmt(s["peak_vram"], False, 2),
            fmt(s["max_lp_diff"], False, 4),
        ]
        print("| " + " | ".join(row) + " |")


def plot_curves(run_data: dict[str, list[dict]], output_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [
        ("eval_em", "Eval EM (split_d_eval)"),
        ("mean_reward", "Train Mean Reward"),
        ("coord_entropy", "Coordinator Entropy"),
        ("search_entropy", "Searcher Entropy"),
        ("kl_sft", "KL to Stage-1 SFT"),
        ("mean_searches", "Mean Searches / Episode"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (key, title) in zip(axes.flat, panels):
        for name, rows in run_data.items():
            pts = [(r["step"], r[key]) for r in rows if r.get(key) is not None]
            if pts:
                xs, ys = zip(*pts)
                ax.plot(xs, ys, marker="o", markersize=3, label=name)
        ax.set_title(title)
        ax.set_xlabel("Step")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    print(f"Saved curve plot to {output_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="Run directories or metrics.jsonl files.")
    parser.add_argument("--plot", type=Path, help="Optional PNG output path for multi-run curves.")
    args = parser.parse_args()

    run_data = {}
    summaries = []
    for path in args.runs:
        name = path.parent.name if path.is_file() else path.name
        rows = load_metrics(path)
        run_data[name] = rows
        summaries.append(summarize_run(name, rows))
    print_table(summaries)
    if args.plot:
        plot_curves(run_data, args.plot)


if __name__ == "__main__":
    main()
