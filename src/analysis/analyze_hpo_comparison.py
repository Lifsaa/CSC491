"""
Aggregate baseline vs tuned results across three repeats and write a report and plots.

Usage:
  python src/analysis/analyze_hpo_comparison.py
"""

from __future__ import annotations

import json
import os
import statistics
from dataclasses import dataclass
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RESULTS_DIR = os.path.join(ROOT, "results", "benchmarks", "hpo")
DOCS_DIR = os.path.join(ROOT, "docs", "experiments")
ASSETS_DIR = os.path.join(ROOT, "docs", "assets")

WORKERS = [1, 2, 4, 8, 16]
BASELINE_FOLDERS = [os.path.join("baseline", f"repeat-{i}") for i in range(1, 4)]
TUNED_FOLDERS = [os.path.join("tuned", f"repeat-{i}") for i in range(1, 4)]

METRICS = [
    ("best_reward", "Best reward", True),
    ("final_reward", "Final reward", True),
    ("avg_reward", "Avg reward", True),
    ("success_rate_pct", "Success rate (%)", True),
    ("total_time_min", "Wall-clock time (min)", False),
    ("avg_episode_len", "Avg episode length", None),
]

BASELINE_COLOR = "#64748b"
TUNED_COLOR = "#0ea5e9"


@dataclass
class Stats:
    mean: float
    std: float | None
    cv: float | None
    values: list[float]
    n: int


def load_worker_json(folder: str, workers: int) -> dict[str, Any]:
    path = os.path.join(RESULTS_DIR, folder, f"workers-{workers:02d}.json")
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def extract_summary(folder: str, workers: int) -> dict[str, float]:
    data = load_worker_json(folder, workers)
    summary = data.get("summary") or {}
    out = {key: float(summary.get(key, 0)) for key, _, _ in METRICS}
    iterations = data.get("iterations") or []
    if iterations:
        rewards = [float(it["reward"]) for it in iterations]
        out["iter_mean_reward"] = round(sum(rewards) / len(rewards), 2)
    else:
        out["iter_mean_reward"] = 0.0
    return out


def compute_stats(values: list[float]) -> Stats:
    n = len(values)
    if n == 0:
        return Stats(0.0, None, None, [], 0)
    mean = statistics.mean(values)
    if n == 1:
        return Stats(mean, None, None, values, n)
    std = statistics.stdev(values)
    cv = (std / abs(mean) * 100) if mean != 0 else None
    return Stats(mean, std, cv, values, n)


def fmt(v: float | None, digits: int = 2, suffix: str = "") -> str:
    if v is None:
        return "—"
    return f"{v:.{digits}f}{suffix}"


def fmt_stats(s: Stats, digits: int = 2, suffix: str = "") -> str:
    if s.n == 0:
        return "—"
    if s.std is None:
        return fmt(s.mean, digits, suffix)
    return f"{s.mean:.{digits}f} ± {s.std:.{digits}f}{suffix}"


def pct_change(baseline: float, tuned: float) -> float | None:
    if baseline == 0:
        return None if tuned == 0 else float("inf")
    return ((tuned - baseline) / abs(baseline)) * 100


def delta_label(metric_key: str, delta: float) -> str:
    higher_better = {
        "best_reward": True,
        "final_reward": True,
        "avg_reward": True,
        "success_rate_pct": True,
        "total_time_min": False,
        "avg_episode_len": None,
        "iter_mean_reward": True,
    }.get(metric_key)
    if higher_better is None:
        return ""
    if delta == 0:
        return " (tie)"
    if higher_better:
        return " (tuned better)" if delta > 0 else " (baseline better)"
    return " (tuned better)" if delta < 0 else " (baseline better)"


def collect_arm(folders: list[str]) -> dict[int, dict[str, Stats]]:
    arm: dict[int, dict[str, Stats]] = {}
    for w in WORKERS:
        arm[w] = {}
        for key, _, _ in METRICS:
            vals = []
            for folder in folders:
                try:
                    vals.append(extract_summary(folder, w)[key])
                except FileNotFoundError:
                    pass
            arm[w][key] = compute_stats(vals)
        iter_vals = []
        for folder in folders:
            try:
                iter_vals.append(extract_summary(folder, w)["iter_mean_reward"])
            except FileNotFoundError:
                pass
        arm[w]["iter_mean_reward"] = compute_stats(iter_vals)
    return arm


def find_outliers(baseline: Stats, tuned: Stats) -> list[str]:
    notes = []
    for label, s in [("baseline", baseline), ("tuned", tuned)]:
        if s.cv is not None and s.cv > 50:
            notes.append(f"High run-to-run variance in {label} (CV={s.cv:.1f}%)")
        if s.n >= 2 and s.std is not None and s.std > 0:
            mean = s.mean
            for i, v in enumerate(s.values):
                if abs(v - mean) > 2 * s.std:
                    notes.append(f"{label} outlier in repeat {i + 1}: {v:.2f} vs mean {mean:.2f}")
    return notes


def plot_scaling(baseline: dict, tuned: dict, metric_key: str, ylabel: str, filename: str) -> str:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.array(WORKERS)

    b_mean = [baseline[w][metric_key].mean for w in WORKERS]
    b_std = [baseline[w][metric_key].std or 0 for w in WORKERS]
    t_mean = [tuned[w][metric_key].mean for w in WORKERS]
    t_std = [tuned[w][metric_key].std or 0 for w in WORKERS]

    ax.errorbar(x, b_mean, yerr=b_std, fmt="o-", color=BASELINE_COLOR, capsize=4, label="Baseline", linewidth=2)
    ax.errorbar(x, t_mean, yerr=t_std, fmt="s-", color=TUNED_COLOR, capsize=4, label="Tuned (HPO)", linewidth=2)

    ax.set_xlabel("Workers", fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(f"{ylabel} vs worker count (mean ± std over 3 runs)", fontsize=11, fontweight="600")
    ax.set_xticks(WORKERS)
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    out = os.path.join(ASSETS_DIR, filename)
    fig.tight_layout()
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_comparison_bars(baseline: dict, tuned: dict, metric_key: str, ylabel: str, filename: str) -> str:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(WORKERS))
    width = 0.35

    b_mean = [baseline[w][metric_key].mean for w in WORKERS]
    t_mean = [tuned[w][metric_key].mean for w in WORKERS]

    ax.bar(x - width / 2, b_mean, width, label="Baseline", color=BASELINE_COLOR)
    ax.bar(x + width / 2, t_mean, width, label="Tuned (HPO)", color=TUNED_COLOR)

    ax.set_xticks(x)
    ax.set_xticklabels([str(w) for w in WORKERS])
    ax.set_xlabel("Workers")
    ax.set_ylabel(ylabel)
    ax.set_title(f"Baseline vs Tuned — {ylabel}", fontweight="600")
    ax.legend(frameon=False)
    ax.grid(True, axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    out = os.path.join(ASSETS_DIR, filename)
    fig.tight_layout()
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def build_markdown(baseline: dict, tuned: dict, plot_paths: dict[str, str]) -> str:
    lines: list[str] = []
    lines.append("# HPO comparison: baseline vs. tuned PPO")
    lines.append("")
    lines.append("**Environment:** LunarLander-v3 · **Algorithm:** PPO · **Iterations:** 30")
    lines.append("")
    lines.append("## Methodology")
    lines.append("")
    lines.append("Results were aggregated across **3 independent repeats** per configuration:")
    lines.append("")
    lines.append("| Arm | Run folders |")
    lines.append("|-----|-------------|")
    baseline_labels = [folder.replace(os.sep, "/") for folder in BASELINE_FOLDERS]
    tuned_labels = [folder.replace(os.sep, "/") for folder in TUNED_FOLDERS]
    lines.append(f"| Baseline (default PPO params) | `{', '.join(baseline_labels)}` |")
    lines.append(f"| Tuned (HPO config) | `{', '.join(tuned_labels)}` |")
    lines.append("")
    lines.append("For each worker count (1, 2, 4, 8, 16), metrics are the **mean ± standard deviation** across the three repeats. ")
    lines.append("Coefficient of variation (CV) = std / |mean| × 100%. Percent change = (tuned − baseline) / |baseline| × 100%.")
    lines.append("")
    # Per-worker tables
    lines.append("## Per-worker results")
    lines.append("")

    all_outliers: list[str] = []
    tuned_wins = 0
    baseline_wins = 0
    ties = 0

    for w in WORKERS:
        lines.append(f"### {w} worker{'s' if w > 1 else ''}")
        lines.append("")
        lines.append("| Metric | Baseline (mean ± std) | Tuned (mean ± std) | Baseline CV% | Tuned CV% | Δ (abs) | Δ (%) | Verdict |")
        lines.append("|--------|----------------------|--------------------|--------------|-----------|---------|-------|---------|")

        for key, label, _ in METRICS + [("iter_mean_reward", "Iter mean reward", True)]:
            b = baseline[w][key]
            t = tuned[w][key]
            delta = t.mean - b.mean
            pct = pct_change(b.mean, t.mean)
            pct_str = "∞" if pct == float("inf") else (fmt(pct, 1, "%") if pct is not None else "—")
            verdict = delta_label(key, delta).strip(" ()") or "—"
            if key in ("best_reward", "final_reward", "avg_reward", "success_rate_pct", "iter_mean_reward"):
                if delta > 0:
                    tuned_wins += 1
                elif delta < 0:
                    baseline_wins += 1
                else:
                    ties += 1
            elif key == "total_time_min":
                if delta < 0:
                    tuned_wins += 1
                elif delta > 0:
                    baseline_wins += 1
                else:
                    ties += 1

            lines.append(
                f"| {label} | {fmt_stats(b)} | {fmt_stats(t)} | "
                f"{fmt(b.cv, 1, '%') if b.cv is not None else '—'} | "
                f"{fmt(t.cv, 1, '%') if t.cv is not None else '—'} | "
                f"{delta:+.2f} | {pct_str} | {verdict} |"
            )

        lines.append("")
        for note in find_outliers(baseline[w]["best_reward"], tuned[w]["best_reward"]):
            all_outliers.append(f"**{w}w best_reward:** {note}")
        for note in find_outliers(baseline[w]["final_reward"], tuned[w]["final_reward"]):
            all_outliers.append(f"**{w}w final_reward:** {note}")

    # Overall comparison table
    lines.append("## Overall comparison")
    lines.append("")
    lines.append("| Workers | Metric | Baseline avg | Tuned avg | Difference | % change |")
    lines.append("|---------|--------|--------------|-----------|------------|----------|")

    primary_metrics = ["best_reward", "final_reward", "avg_reward", "success_rate_pct", "total_time_min"]
    for w in WORKERS:
        for key in primary_metrics:
            label = next(m[1] for m in METRICS if m[0] == key)
            b = baseline[w][key].mean
            t = tuned[w][key].mean
            delta = t - b
            pct = pct_change(b, t)
            pct_str = "∞" if pct == float("inf") else (fmt(pct, 1, "%") if pct is not None else "—")
            lines.append(f"| {w} | {label} | {fmt(b)} | {fmt(t)} | {delta:+.2f} | {pct_str} |")

    lines.append("")

    # Best worker analysis
    lines.append("## Best worker count")
    lines.append("")
    b_best_by_w = {w: baseline[w]["best_reward"].mean for w in WORKERS}
    t_best_by_w = {w: tuned[w]["best_reward"].mean for w in WORKERS}
    b_final_by_w = {w: baseline[w]["final_reward"].mean for w in WORKERS}
    t_final_by_w = {w: tuned[w]["final_reward"].mean for w in WORKERS}

    best_b_workers = max(b_best_by_w, key=b_best_by_w.get)
    best_t_workers = max(t_best_by_w, key=t_best_by_w.get)
    best_t_final_workers = max(t_final_by_w, key=t_final_by_w.get)

    lines.append(f"- **Best baseline best_reward:** {best_b_workers} workers ({fmt(b_best_by_w[best_b_workers])})")
    lines.append(f"- **Best tuned best_reward:** {best_t_workers} workers ({fmt(t_best_by_w[best_t_workers])})")
    lines.append(f"- **Best tuned final_reward:** {best_t_final_workers} workers ({fmt(t_final_by_w[best_t_final_workers])})")
    lines.append("")

    # Key findings
    lines.append("## Findings")
    lines.append("")

    reward_metrics = tuned_wins + baseline_wins + ties
    lines.append(f"### Does tuning consistently improve performance?")
    lines.append("")
    lines.append(
        f"Across reward-related metrics (best, final, avg, success rate, iter mean), "
        f"**tuned wins {tuned_wins}/{reward_metrics}** comparisons, "
        f"baseline wins {baseline_wins}/{reward_metrics}, ties {ties}/{reward_metrics}."
    )
    lines.append("")

    # Worker-specific narrative
    lines.append("### Scaling behavior")
    lines.append("")
    for w in WORKERS:
        b_br = baseline[w]["best_reward"].mean
        t_br = tuned[w]["best_reward"].mean
        pct = pct_change(b_br, t_br)
        direction = "improves" if pct and pct > 0 else ("regresses" if pct and pct < 0 else "is unchanged")
        pct_s = fmt(pct, 1, "%") if pct is not None and pct != float("inf") else "large gain"
        lines.append(f"- **{w}w:** tuned best reward {direction} vs baseline ({pct_s})")

    lines.append("")
    lines.append("### Anomalies and variance")
    lines.append("")
    if all_outliers:
        for note in all_outliers:
            lines.append(f"- {note}")
    else:
        lines.append("- No extreme outliers (>2σ from mean) detected in best/final reward.")
    lines.append("")
    high_cv = []
    for w in WORKERS:
        for arm_name, arm in [("baseline", baseline), ("tuned", tuned)]:
            for key in ["best_reward", "final_reward"]:
                s = arm[w][key]
                if s.cv is not None and s.cv > 30:
                    high_cv.append(f"{w}w {arm_name} {key}: CV={s.cv:.1f}%")
    if high_cv:
        lines.append("**Elevated run-to-run variance (CV > 30%):**")
        for item in high_cv:
            lines.append(f"- {item}")
    else:
        lines.append("Run-to-run variance is moderate across most configurations.")

    lines.append("")
    lines.append("## Charts")
    lines.append("")
    for name, path in plot_paths.items():
        rel = os.path.relpath(path, DOCS_DIR).replace(os.sep, "/")
        lines.append(f"### {name}")
        lines.append("")
        lines.append(f"![{name}]({rel})")
        lines.append("")

    lines.append("## Best reward from each repeat")
    lines.append("")
    lines.append("| Workers | Baseline r1 | r2 | r3 | Tuned r1 | r2 | r3 |")
    lines.append("|---------|-------------|----|----|----------|----|----|")
    for w in WORKERS:
        b_vals = [extract_summary(f, w)["best_reward"] for f in BASELINE_FOLDERS]
        t_vals = [extract_summary(f, w)["best_reward"] for f in TUNED_FOLDERS]
        lines.append(
            f"| {w} | {fmt(b_vals[0])} | {fmt(b_vals[1])} | {fmt(b_vals[2])} | "
            f"{fmt(t_vals[0])} | {fmt(t_vals[1])} | {fmt(t_vals[2])} |"
        )

    lines.append("")
    lines.append("---")
    lines.append("*Generated by `src/analysis/analyze_hpo_comparison.py`.*")
    return "\n".join(lines)


def main() -> None:
    os.makedirs(DOCS_DIR, exist_ok=True)
    os.makedirs(ASSETS_DIR, exist_ok=True)
    baseline = collect_arm(BASELINE_FOLDERS)
    tuned = collect_arm(TUNED_FOLDERS)

    plot_paths = {
        "Best reward scaling": plot_scaling(baseline, tuned, "best_reward", "Best reward", "hpo-best-reward-scaling.png"),
        "Final reward scaling": plot_scaling(baseline, tuned, "final_reward", "Final reward", "hpo-final-reward-scaling.png"),
        "Success rate scaling": plot_scaling(baseline, tuned, "success_rate_pct", "Success rate (%)", "hpo-success-rate-scaling.png"),
        "Wall-clock time scaling": plot_scaling(baseline, tuned, "total_time_min", "Wall-clock time (min)", "hpo-training-time-scaling.png"),
        "Best reward bar chart": plot_comparison_bars(baseline, tuned, "best_reward", "Best reward", "hpo-best-reward-bars.png"),
        "Final reward bar chart": plot_comparison_bars(baseline, tuned, "final_reward", "Final reward", "hpo-final-reward-bars.png"),
    }

    md = build_markdown(baseline, tuned, plot_paths)
    out_path = os.path.join(DOCS_DIR, "hpo-comparison.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(md)

    print(f"Wrote {out_path}")
    for p in plot_paths.values():
        print(f"Wrote {p}")


if __name__ == "__main__":
    main()
