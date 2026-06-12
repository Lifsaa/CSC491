"""
Plot baseline vs HPO-tuned PPO comparisons.

Usage:
  python src/plot_hpo_comparison.py
"""

from __future__ import annotations

import json
import os
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
DOCS_DIR = os.path.join(os.path.dirname(__file__), "..", "docs")

WORKER_COUNTS = [1, 2, 4, 8, 16]
COLORS = {1: "#2563eb", 2: "#7c3aed", 4: "#059669", 8: "#d97706", 16: "#dc2626"}
BASELINE_COLOR = "#64748b"
TUNED_COLOR = "#0ea5e9"

HORIZONS: dict[str, dict[str, list[str]]] = {
    "30-iter": {
        "baseline": [
            "nautilus3",
            "nautilus3_2",
            "nautilus3_3",
            "nautilus4_1",
            "nautilus4_2",
            "nautilus4_3",
        ],
        "tuned": ["nautilus5_1", "nautilus5_2", "nautilus5_3"],
    },
    "200-iter": {
        "baseline": ["long_test(3)"],
        "tuned": ["long_test(5)"],
    },
}


def run_json_path(run_name: str, workers: int) -> str:
    return os.path.join(
        RESULTS_DIR, "runs", run_name, f"{workers}w_cpu_{run_name}.json"
    )


def load_run(run_name: str, workers: int) -> dict | None:
    path = run_json_path(run_name, workers)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def reward_series(data: dict) -> tuple[list[int], list[float]]:
    iterations = data.get("iterations") or []
    xs = [int(it["iteration"]) for it in iterations]
    ys = [float(it["reward"]) for it in iterations]
    return xs, ys


def load_curves(run_names: list[str], workers: int) -> list[tuple[list[int], list[float]]]:
    curves: list[tuple[list[int], list[float]]] = []
    for name in run_names:
        data = load_run(name, workers)
        if data is not None:
            curves.append(reward_series(data))
    return curves


def align_curves(curves: list[tuple[list[int], list[float]]]) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    if not curves:
        return np.array([]), np.array([]), None
    max_len = max(len(ys) for _, ys in curves)
    xs = curves[0][0]
    if len(xs) < max_len:
        xs = list(range(1, max_len + 1))
    matrix = []
    for _, ys in curves:
        padded = ys + [ys[-1]] * (max_len - len(ys)) if ys else [0.0] * max_len
        matrix.append(padded[:max_len])
    arr = np.array(matrix, dtype=float)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0) if arr.shape[0] > 1 else None
    return np.array(xs[:max_len]), mean, std


def summary_mean(run_names: list[str], workers: int, key: str) -> float | None:
    values = []
    for name in run_names:
        data = load_run(name, workers)
        if data is None:
            continue
        val = (data.get("summary") or {}).get(key)
        if val is not None:
            values.append(float(val))
    if not values:
        return None
    return statistics.mean(values)


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", which="both", length=0)
    ax.grid(True, alpha=0.25)


def plot_reward_curves_horizon(horizon_key: str, groups: dict[str, list[str]]) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True)
    axes_flat = axes.flatten()

    for idx, workers in enumerate(WORKER_COUNTS):
        ax = axes_flat[idx]
        base_x, base_mean, base_std = align_curves(load_curves(groups["baseline"], workers))
        tuned_x, tuned_mean, tuned_std = align_curves(load_curves(groups["tuned"], workers))

        if len(base_x):
            ax.plot(base_x, base_mean, color=BASELINE_COLOR, linewidth=2, label="Baseline")
            if base_std is not None:
                ax.fill_between(base_x, base_mean - base_std, base_mean + base_std, color=BASELINE_COLOR, alpha=0.15)
        if len(tuned_x):
            ax.plot(tuned_x, tuned_mean, color=TUNED_COLOR, linewidth=2, label="Tuned (HPO)")
            if tuned_std is not None:
                ax.fill_between(tuned_x, tuned_mean - tuned_std, tuned_mean + tuned_std, color=TUNED_COLOR, alpha=0.15)

        ax.axhline(0, color="#94a3b8", linewidth=0.6, linestyle="--")
        ax.axhline(200, color="#22c55e", linewidth=0.6, linestyle=":", alpha=0.7)
        ax.set_title(f"{workers} workers", fontsize=10, fontweight="600")
        style_axes(ax)

    axes_flat[-1].axis("off")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower right", bbox_to_anchor=(0.98, 0.02), frameon=False)
    fig.supxlabel("Iteration", fontsize=10)
    fig.supylabel("Mean reward", fontsize=10)
    fig.suptitle(f"Baseline vs HPO-tuned reward curves ({horizon_key})", fontsize=12, fontweight="600")
    fig.tight_layout()

    slug = horizon_key.replace("-", "")
    out = os.path.join(DOCS_DIR, f"hpo_curves_{slug}.png")
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_metric_bars(horizon_key: str, groups: dict[str, list[str]], metric_key: str, ylabel: str, filename_suffix: str) -> None:
    baseline_vals = []
    tuned_vals = []
    labels = []

    for w in WORKER_COUNTS:
        b = summary_mean(groups["baseline"], w, metric_key)
        t = summary_mean(groups["tuned"], w, metric_key)
        if b is None and t is None:
            continue
        labels.append(str(w))
        baseline_vals.append(b if b is not None else 0)
        tuned_vals.append(t if t is not None else 0)

    if not labels:
        return

    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - width / 2, baseline_vals, width, label="Baseline", color=BASELINE_COLOR)
    ax.bar(x + width / 2, tuned_vals, width, label="Tuned (HPO)", color=TUNED_COLOR)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Workers", fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(f"{ylabel} — {horizon_key}", fontsize=11, fontweight="600")
    ax.legend(frameon=False)
    style_axes(ax)
    fig.tight_layout()

    out = os.path.join(DOCS_DIR, f"hpo_{filename_suffix}_{horizon_key.replace('-', '')}.png")
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_combined_metrics_bars() -> None:
    """Single figure with best/final/success/time panels for both horizons."""
    metrics = [
        ("best_reward", "Best reward"),
        ("final_reward", "Final reward"),
        ("success_rate_pct", "Success rate (%)"),
        ("total_time_min", "Wall-clock time (min)"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    for row, (horizon_key, groups) in enumerate(HORIZONS.items()):
        for col, (metric_key, ylabel) in enumerate(metrics):
            ax = axes[row, col]
            baseline_vals = []
            tuned_vals = []
            for w in WORKER_COUNTS:
                baseline_vals.append(summary_mean(groups["baseline"], w, metric_key) or 0)
                tuned_vals.append(summary_mean(groups["tuned"], w, metric_key) or 0)

            x = np.arange(len(WORKER_COUNTS))
            width = 0.35
            ax.bar(x - width / 2, baseline_vals, width, color=BASELINE_COLOR, label="Baseline")
            ax.bar(x + width / 2, tuned_vals, width, color=TUNED_COLOR, label="Tuned")
            ax.set_xticks(x)
            ax.set_xticklabels([str(w) for w in WORKER_COUNTS])
            ax.set_title(f"{horizon_key}: {ylabel}", fontsize=9)
            style_axes(ax)
            if col == 0:
                ax.set_ylabel(ylabel, fontsize=9)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02), frameon=False)
    fig.tight_layout()
    out = os.path.join(DOCS_DIR, "hpo_metrics_bars.png")
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    os.makedirs(DOCS_DIR, exist_ok=True)
    for horizon_key, groups in HORIZONS.items():
        plot_reward_curves_horizon(horizon_key, groups)
        plot_metric_bars(horizon_key, groups, "best_reward", "Best reward", "best_reward")
        plot_metric_bars(horizon_key, groups, "success_rate_pct", "Success rate (%)", "success_rate")
    plot_combined_metrics_bars()


if __name__ == "__main__":
    main()
