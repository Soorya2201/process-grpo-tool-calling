"""Aggregate runs into results/: a markdown table, a JSON summary, figures and significance tests.

    python scripts/report.py --runs runs --prefix bfcl-qwen1.5b --out results/bfcl

For each arm: mean +- std over seeds of every BFCL aggregate and category, ToolACE held-out
success, and training time. Significance: a hierarchical bootstrap that resamples training
seeds (paired by seed) and BFCL entries within each category, recomputes the leaderboard
aggregates, and reports each difference with a 95% CI, the share of draws in which it is <= 0,
and the per-seed differences.
"""

from __future__ import annotations

import argparse
import json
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


NON_LIVE_SIMPLE = ["simple_python", "simple_java", "simple_javascript"]
NON_LIVE_OTHER = ["multiple", "parallel", "parallel_multiple"]
LIVE = ["live_simple", "live_multiple", "live_parallel", "live_parallel_multiple"]
IRRELEVANCE = ["irrelevance", "live_irrelevance"]
CATS = NON_LIVE_SIMPLE + NON_LIVE_OTHER + LIVE + IRRELEVANCE
METRICS = ["non_live_ast", "live_ast", "ast_mean", "irrelevance"]


def entry_matrix(run_dir: Path) -> Dict[str, Dict[str, float]]:
    """category -> {BFCL entry id -> 1.0 if the official checker accepted it}."""
    out: Dict[str, Dict[str, float]] = defaultdict(dict)
    with open(run_dir / "eval_records.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if r["split"].startswith("bfcl/"):
                out[r["split"][5:]][r["id"]] = float(r["valid"])
    return out


def bfcl_metrics(acc: Dict, live_n: Dict[str, int]) -> Dict:
    """Leaderboard aggregates from per-category accuracies, as in tau_rlvr.bfcl.summarize:
    Non-Live AST is the unweighted mean of simple (mean of 3 languages), multiple, parallel and
    parallel_multiple; Live AST is weighted by entry count. Works on floats or numpy arrays."""
    simple = sum(acc[c] for c in NON_LIVE_SIMPLE) / len(NON_LIVE_SIMPLE)
    nl = (simple + sum(acc[c] for c in NON_LIVE_OTHER)) / 4
    live = sum(acc[c] * live_n[c] for c in LIVE) / sum(live_n.values())
    return {"non_live_ast": nl, "live_ast": live, "ast_mean": (nl + live) / 2,
            "irrelevance": sum(acc[c] for c in IRRELEVANCE) / len(IRRELEVANCE)}


def _align(xs: List[Dict], ys: List[Dict]):
    """Pair runs by seed; an arm with a single run (the untrained base) is reused for every seed."""
    k = max(len(xs), len(ys))
    return (xs if len(xs) == k else xs * k), (ys if len(ys) == k else ys * k), k


def hierarchical_bootstrap(xs: List[Dict], ys: List[Dict], n: int = 10000, seed: int = 0) -> Dict[str, Dict]:
    """Difference y - x on each leaderboard metric. Every draw resamples training seeds (the same
    seed indices for both arms) and BFCL entries within each category (the same entries for both
    arms), then recomputes the aggregates. Returns diff, 95% CI and P(diff <= 0) per metric."""
    import numpy as np

    rng = np.random.default_rng(seed)
    xs, ys, k = _align(xs, ys)
    seed_idx = rng.integers(0, k, size=(n, k))
    acc_x, acc_y, pt_x, pt_y, live_n = {}, {}, {}, {}, {}
    for c in CATS:
        ids = sorted(set.intersection(*(set(m[c]) for m in xs + ys)))
        X = np.array([[m[c][i] for i in ids] for m in xs])      # seeds x entries
        Y = np.array([[m[c][i] for i in ids] for m in ys])
        e = rng.integers(0, len(ids), size=(n, len(ids)))       # resampled entries, one row per draw
        cx = np.stack([X[s][e].mean(1) for s in range(k)], 1)  # (draws, seeds)
        cy = np.stack([Y[s][e].mean(1) for s in range(k)], 1)
        acc_x[c] = np.take_along_axis(cx, seed_idx, 1).mean(1)
        acc_y[c] = np.take_along_axis(cy, seed_idx, 1).mean(1)
        pt_x[c], pt_y[c] = float(X.mean()), float(Y.mean())
        if c in LIVE:
            live_n[c] = len(ids)
    mx, my = bfcl_metrics(acc_x, live_n), bfcl_metrics(acc_y, live_n)
    px, py = bfcl_metrics(pt_x, live_n), bfcl_metrics(pt_y, live_n)
    out = {}
    for m in METRICS:
        d = np.sort(my[m] - mx[m])
        out[m] = {"diff": py[m] - px[m], "ci95": [float(d[int(0.025 * n)]), float(d[int(0.975 * n)])],
                  "p_le_0": float((d <= 0).mean()), "seeds": k}
    return out


def seed_paired(xs: List[Dict], ys: List[Dict], metric: str) -> List[float]:
    """Per-seed differences y_k - x_k on one metric."""
    xs, ys, _ = _align(xs, ys)
    out = []
    for x, y in zip(xs, ys):
        live_n = {c: len(x[c]) for c in LIVE}
        ax = {c: statistics.mean(x[c].values()) for c in CATS}
        ay = {c: statistics.mean(y[c].values()) for c in CATS}
        out.append(bfcl_metrics(ay, live_n)[metric] - bfcl_metrics(ax, live_n)[metric])
    return out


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
    mats = {arm: [entry_matrix(d) for d in dirs] for arm, dirs in arms.items()}
    for x, y in [("binary_grpo", "process_grpo"), ("binary_grpo", "process_scalar"),
                 ("process_scalar", "process_grpo"), ("base", "process_grpo"), ("base", "binary_grpo")]:
        if x in mats and y in mats:
            t = hierarchical_bootstrap(mats[x], mats[y])
            for m in METRICS:
                t[m]["per_seed"] = seed_paired(mats[x], mats[y], m)
            tests[f"{y} - {x}"] = t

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
    lines += ["", "Differences on the BFCL leaderboard metrics (points). 95% CI and P(diff <= 0) from a "
              "hierarchical bootstrap (10,000 draws) that resamples training seeds (paired by seed) and "
              "BFCL entries within each category; 'per seed' lists the seed-paired differences.", "",
              "| Comparison | metric | difference | 95% CI | P(diff <= 0) | per seed |", "|---|---|---:|---|---:|---|"]
    for name, t in tests.items():
        for m in METRICS:
            r = t[m]
            lines.append(f"| {name} | {m} | {100 * r['diff']:+.2f} | [{100 * r['ci95'][0]:+.2f}, "
                         f"{100 * r['ci95'][1]:+.2f}] | {r['p_le_0']:.4f} | "
                         + ", ".join(f"{100 * v:+.1f}" for v in r["per_seed"]) + " |")
    (out / "table.md").write_text("\n".join(lines) + "\n")
    (out / "summary.json").write_text(json.dumps({"arms": summary, "bootstrap": tests}, indent=1))
    print("\n".join(lines))
    try:
        plot(arms, summary, out)
    except ImportError:
        print("(matplotlib not installed; skipped figures)")


if __name__ == "__main__":
    main()
