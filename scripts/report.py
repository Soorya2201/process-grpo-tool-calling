"""Aggregate runs into results/: a markdown table, a JSON summary, figures and significance tests.

    python scripts/report.py --runs runs --prefix bfcl-qwen1.5b --out results/bfcl

For each arm: mean +- std over seeds of every BFCL aggregate and category, ToolACE held-out
success, and training time. Significance: a paired bootstrap over BFCL entries (each entry's
correctness averaged over an arm's seeds), reporting the difference between two arms with a
95% CI and the share of resamples in which it is <= 0.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

ARM_ORDER = ["base", "binary_grpo", "outcome_grpo", "process_scalar", "process_grpo"]
ARM_LABEL = {"base": "Base model (no RL)", "binary_grpo": "GRPO, binary reward (Tool-N1 recipe)",
             "outcome_grpo": "GRPO, summed outcome rewards", "process_scalar": "GRPO, process reward (scalar)",
             "process_grpo": "Process-GRPO (process reward + token-level advantages)"}
HEADLINE = ["bfcl.non_live_ast", "bfcl.live_ast", "bfcl.ast_mean", "bfcl.acc/irrelevance",
            "bfcl.acc/live_irrelevance", "toolace_heldout.task_success"]


def flatten(d: Dict, prefix: str = "") -> Dict[str, float]:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[key] = float(v)
    return out


def load_runs(root: Path, prefix: str) -> Dict[str, List[Path]]:
    arms: Dict[str, List[Path]] = defaultdict(list)
    for d in sorted(root.glob(f"{prefix}-*-s*")):
        if (d / "metrics.json").exists():
            arm = d.name[len(prefix) + 1:].rsplit("-s", 1)[0]
            arms[arm].append(d)
    return arms


def entry_scores(run_dirs: List[Path]) -> Dict[str, float]:
    """BFCL entry id -> mean correctness over this arm's seeds."""
    acc: Dict[str, List[float]] = defaultdict(list)
    for d in run_dirs:
        with open(d / "eval_records.jsonl") as f:
            for line in f:
                r = json.loads(line)
                if r["split"].startswith("bfcl/") and r["split"] not in ("bfcl/live_relevance",):
                    acc[r["id"]].append(float(r["valid"]))
    return {k: sum(v) / len(v) for k, v in acc.items()}


def paired_bootstrap(a: Dict[str, float], b: Dict[str, float], n: int = 10000, seed: int = 0) -> Dict[str, float]:
    ids = sorted(set(a) & set(b))
    diffs = [b[i] - a[i] for i in ids]
    rng = random.Random(seed)
    stats = []
    for _ in range(n):
        s = [diffs[rng.randrange(len(diffs))] for _ in diffs]
        stats.append(sum(s) / len(s))
    stats.sort()
    return {"n_entries": len(ids), "diff": sum(diffs) / len(diffs), "ci95": [stats[int(0.025 * n)], stats[int(0.975 * n)]],
            "p_le_0": sum(x <= 0 for x in stats) / n}


def mean_std(xs: List[float]) -> str:
    if len(xs) == 1:
        return f"{100 * xs[0]:.1f}"
    return f"{100 * statistics.mean(xs):.1f} ± {100 * statistics.stdev(xs):.1f}"


def plot(arms: Dict[str, List[Path]], summary: Dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    present = [a for a in ARM_ORDER if a in arms]
    colors = {"base": "#9e9e9e", "binary_grpo": "#e07b39", "outcome_grpo": "#c9a227",
              "process_scalar": "#5b8fd6", "process_grpo": "#1f4e9c"}

    # 1. headline bars with seed error bars
    keys = [("bfcl.non_live_ast", "Non-Live AST"), ("bfcl.live_ast", "Live AST"),
            ("bfcl.acc/irrelevance", "Irrelevance"), ("toolace_heldout.task_success", "ToolACE held-out")]
    fig, ax = plt.subplots(figsize=(9, 4))
    w = 0.8 / len(present)
    for i, arm in enumerate(present):
        vals = [summary[arm]["mean"].get(k, 0) * 100 for k, _ in keys]
        errs = [summary[arm]["std"].get(k, 0) * 100 for k, _ in keys]
        ax.bar([x + i * w for x in range(len(keys))], vals, w, yerr=errs, capsize=3, label=ARM_LABEL[arm],
               color=colors[arm])
    ax.set_xticks([x + w * (len(present) - 1) / 2 for x in range(len(keys))], [k[1] for k in keys])
    ax.set_ylabel("accuracy (%)")
    ax.set_title("BFCL (official checker) and ToolACE held-out, Qwen2.5-1.5B-Instruct")
    ax.legend(fontsize=7, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "bfcl_headline.png", dpi=160)
    plt.close(fig)

    # 2. training curves: reward and step labels (mean over seeds, smoothed)
    def series(d: Path, key: str) -> List[float]:
        p = d / "log_history.json"
        if not p.exists():
            return []
        return [h[key] for h in json.loads(p.read_text()) if key in h]

    def smooth(xs: List[float], k: int = 10) -> List[float]:
        return [sum(xs[max(0, i - k + 1): i + 1]) / len(xs[max(0, i - k + 1): i + 1]) for i in range(len(xs))]

    panels = [("reward", "training reward (own scale per arm)"), ("steps/correct", "share of CORRECT steps"),
              ("steps/hallucinated", "share of HALLUCINATED steps"), ("completion_length", "completion length (tokens)")]
    fig, axes = plt.subplots(1, len(panels), figsize=(16, 3.4))
    for ax, (key, title) in zip(axes, panels):
        for arm in present:
            runs = [series(d, key) for d in arms[arm]]
            runs = [r for r in runs if r]
            if not runs:
                continue
            n = min(len(r) for r in runs)
            avg = [sum(r[i] for r in runs) / len(runs) for i in range(n)]
            ax.plot(smooth(avg), label=ARM_LABEL[arm], color=colors[arm])
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("step")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--prefix", default="bfcl-qwen1.5b")
    ap.add_argument("--out", default="results/bfcl")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    arms = load_runs(Path(a.runs), a.prefix)
    if not arms:
        raise SystemExit(f"no finished runs matching {a.runs}/{a.prefix}-*")
    summary = {}
    for arm, dirs in arms.items():
        flats = [flatten(json.loads((d / "metrics.json").read_text())) for d in dirs]
        keys = sorted(set.intersection(*(set(f) for f in flats)))
        summary[arm] = {
            "seeds": [json.loads((d / "config.json").read_text())["seed"] for d in dirs],
            "mean": {k: statistics.mean(f[k] for f in flats) for k in keys},
            "std": {k: (statistics.stdev(f[k] for f in flats) if len(flats) > 1 else 0.0) for k in keys},
            "values": {k: [f[k] for f in flats] for k in keys},
        }

    tests = {}
    scores = {arm: entry_scores(d) for arm, d in arms.items()}
    for x, y in [("base", "process_grpo"), ("binary_grpo", "process_grpo"), ("binary_grpo", "process_scalar"),
                 ("process_scalar", "process_grpo"), ("base", "binary_grpo")]:
        if x in scores and y in scores:
            tests[f"{y} - {x}"] = paired_bootstrap(scores[x], scores[y])

    present = [a for a in ARM_ORDER if a in arms]
    cats = sorted({k for arm in present for k in summary[arm]["mean"] if k.startswith("bfcl.acc/")})
    lines = ["| Arm | seeds | " + " | ".join(k.split(".", 1)[1] for k in HEADLINE) + " |",
             "|---|---|" + "---:|" * len(HEADLINE)]
    for arm in present:
        s = summary[arm]
        lines.append(f"| {ARM_LABEL[arm]} | {len(s['seeds'])} | "
                     + " | ".join(mean_std(s["values"][k]) if k in s["values"] else "–" for k in HEADLINE) + " |")
    lines += ["", "| Arm | " + " | ".join(c.split("/", 1)[1] for c in cats) + " |", "|---|" + "---:|" * len(cats)]
    for arm in present:
        s = summary[arm]
        lines.append(f"| {arm} | " + " | ".join(mean_std(s["values"][c]) if c in s["values"] else "–"
                                                for c in cats) + " |")
    lines += ["", "Paired bootstrap over BFCL entries (10,000 resamples; entry score = mean over seeds):", "",
              "| Comparison | entries | difference (pts) | 95% CI | P(diff <= 0) |", "|---|---:|---:|---|---:|"]
    for name, t in tests.items():
        lines.append(f"| {name} | {t['n_entries']} | {100 * t['diff']:+.2f} | "
                     f"[{100 * t['ci95'][0]:+.2f}, {100 * t['ci95'][1]:+.2f}] | {t['p_le_0']:.4f} |")
    (out / "table.md").write_text("\n".join(lines) + "\n")
    (out / "summary.json").write_text(json.dumps({"arms": summary, "bootstrap": tests}, indent=1))
    print("\n".join(lines))
    try:
        plot(arms, summary, out)
    except ImportError:
        print("(matplotlib not installed; skipped figures)")


if __name__ == "__main__":
    main()
