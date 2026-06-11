"""
Compare baseline (default PPO hyperparameters) vs HPO-tuned runs.

Usage:
  python src/compare_hpo.py
"""

from __future__ import annotations

import json
import os
import statistics
from dataclasses import dataclass
from typing import Any

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
WORKER_COUNTS = [1, 2, 4, 8, 16]
REWARD_THRESHOLDS = [0, 200]

# Run groups per horizon: baseline = default params, tuned = --config hpo_params.json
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


@dataclass
class RunMetrics:
    run_name: str
    workers: int
    best_reward: float
    final_reward: float
    avg_reward: float
    success_rate_pct: float
    total_time_min: float
    reward_auc: float
    iters_to_threshold: dict[int, int | None]


def run_json_path(run_name: str, workers: int) -> str:
    return os.path.join(
        RESULTS_DIR, "runs", run_name, f"{workers}w_cpu_{run_name}.json"
    )


def load_run(run_name: str, workers: int) -> dict[str, Any]:
    path = run_json_path(run_name, workers)
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def reward_auc(iterations: list[dict[str, Any]]) -> float:
    if not iterations:
        return 0.0
    rewards = [float(it["reward"]) for it in iterations]
    return round(sum(rewards) / len(rewards), 2)


def first_iter_at_threshold(iterations: list[dict[str, Any]], threshold: float) -> int | None:
    for it in iterations:
        if float(it["reward"]) >= threshold:
            return int(it["iteration"])
    return None


def extract_metrics(run_name: str, workers: int, data: dict[str, Any]) -> RunMetrics:
    summary = data.get("summary") or {}
    iterations = data.get("iterations") or []
    iters_to_threshold = {
        t: first_iter_at_threshold(iterations, t) for t in REWARD_THRESHOLDS
    }
    return RunMetrics(
        run_name=run_name,
        workers=workers,
        best_reward=float(summary.get("best_reward", 0)),
        final_reward=float(summary.get("final_reward", 0)),
        avg_reward=float(summary.get("avg_reward", 0)),
        success_rate_pct=float(summary.get("success_rate_pct", 0)),
        total_time_min=float(summary.get("total_time_min", 0)),
        reward_auc=reward_auc(iterations),
        iters_to_threshold=iters_to_threshold,
    )


def load_group_metrics(run_names: list[str], workers: int) -> list[RunMetrics]:
    out: list[RunMetrics] = []
    for name in run_names:
        try:
            data = load_run(name, workers)
            out.append(extract_metrics(name, workers, data))
        except FileNotFoundError:
            continue
    return out


@dataclass
class AggregatedMetrics:
    n: int
    best_reward: tuple[float, float | None]
    final_reward: tuple[float, float | None]
    avg_reward: tuple[float, float | None]
    success_rate_pct: tuple[float, float | None]
    total_time_min: tuple[float, float | None]
    reward_auc: tuple[float, float | None]
    iters_to_0: tuple[float | None, float | None]
    iters_to_200: tuple[float | None, float | None]


def _mean_std(values: list[float]) -> tuple[float, float | None]:
    if not values:
        return 0.0, None
    if len(values) == 1:
        return values[0], None
    return round(statistics.mean(values), 2), round(statistics.stdev(values), 2)


def _mean_std_optional(values: list[int | None]) -> tuple[float | None, float | None]:
    present = [v for v in values if v is not None]
    if not present:
        return None, None
    if len(present) == 1:
        return float(present[0]), None
    return round(statistics.mean(present), 2), round(statistics.stdev(present), 2)


def aggregate(metrics: list[RunMetrics]) -> AggregatedMetrics | None:
    if not metrics:
        return None
    return AggregatedMetrics(
        n=len(metrics),
        best_reward=_mean_std([m.best_reward for m in metrics]),
        final_reward=_mean_std([m.final_reward for m in metrics]),
        avg_reward=_mean_std([m.avg_reward for m in metrics]),
        success_rate_pct=_mean_std([m.success_rate_pct for m in metrics]),
        total_time_min=_mean_std([m.total_time_min for m in metrics]),
        reward_auc=_mean_std([m.reward_auc for m in metrics]),
        iters_to_0=_mean_std_optional([m.iters_to_threshold.get(0) for m in metrics]),
        iters_to_200=_mean_std_optional([m.iters_to_threshold.get(200) for m in metrics]),
    )


def fmt_agg(value: tuple[float | None, float | None], suffix: str = "") -> str:
    mean, std = value
    if mean is None:
        return "—"
    if std is None:
        return f"{mean:.2f}{suffix}"
    return f"{mean:.2f} ± {std:.2f}{suffix}"


def pct_change(baseline: float, tuned: float) -> str:
    if baseline == 0:
        if tuned == 0:
            return "0%"
        return "∞"
    return f"{((tuned - baseline) / abs(baseline)) * 100:+.1f}%"


def delta_str(baseline: float | None, tuned: float | None, higher_is_better: bool = True) -> str:
    if baseline is None or tuned is None:
        return "—"
    delta = tuned - baseline
    sign = "+" if delta >= 0 else ""
    verdict = ""
    if higher_is_better:
        verdict = " (tuned wins)" if delta > 0 else (" (baseline wins)" if delta < 0 else " (tie)")
    else:
        verdict = " (tuned wins)" if delta < 0 else (" (baseline wins)" if delta > 0 else " (tie)")
    return f"{sign}{delta:.2f}{verdict}"


def print_horizon_table(horizon: str, groups: dict[str, list[str]]) -> dict[str, int]:
    print(f"\n{'=' * 72}")
    print(f"Horizon: {horizon}")
    print(f"  Baseline runs ({len(groups['baseline'])}): {', '.join(groups['baseline'])}")
    print(f"  Tuned runs    ({len(groups['tuned'])}): {', '.join(groups['tuned'])}")
    print(f"{'=' * 72}\n")

    wins = {"tuned": 0, "baseline": 0, "tie": 0}
    metric_rows = [
        ("Best reward", "best_reward", True),
        ("Final reward", "final_reward", True),
        ("Avg reward (AUC proxy)", "avg_reward", True),
        ("Mean reward (iter avg)", "reward_auc", True),
        ("Success rate %", "success_rate_pct", True),
        ("Wall-clock time (min)", "total_time_min", False),
    ]

    headers = ["Workers", "Metric", "Baseline", "Tuned", "Delta", "% change"]
    rows: list[list[str]] = []

    for workers in WORKER_COUNTS:
        base_agg = aggregate(load_group_metrics(groups["baseline"], workers))
        tuned_agg = aggregate(load_group_metrics(groups["tuned"], workers))
        if base_agg is None or tuned_agg is None:
            rows.append([str(workers), "(missing data)", "—", "—", "—", "—"])
            continue

        for label, field, higher_is_better in metric_rows:
            b_mean = getattr(base_agg, field)[0]
            t_mean = getattr(tuned_agg, field)[0]
            b_fmt = fmt_agg(getattr(base_agg, field))
            t_fmt = fmt_agg(getattr(tuned_agg, field))
            d = delta_str(b_mean, t_mean, higher_is_better=higher_is_better)
            pct = pct_change(b_mean, t_mean) if b_mean is not None and t_mean is not None else "—"
            rows.append([str(workers), label, b_fmt, t_fmt, d, pct])

            if b_mean is not None and t_mean is not None:
                if t_mean > b_mean if higher_is_better else t_mean < b_mean:
                    wins["tuned"] += 1
                elif t_mean < b_mean if higher_is_better else t_mean > b_mean:
                    wins["baseline"] += 1
                else:
                    wins["tie"] += 1

        # Iterations to threshold (lower is better)
        for threshold, field in [(0, "iters_to_0"), (200, "iters_to_200")]:
            b_mean, _ = getattr(base_agg, field)
            t_mean, _ = getattr(tuned_agg, field)
            b_fmt = fmt_agg(getattr(base_agg, field))
            t_fmt = fmt_agg(getattr(tuned_agg, field))
            d = delta_str(b_mean, t_mean, higher_is_better=False)
            pct = pct_change(b_mean, t_mean) if b_mean is not None and t_mean is not None else "—"
            rows.append(
                [
                    str(workers),
                    f"Iters to reward>={threshold}",
                    b_fmt,
                    t_fmt,
                    d,
                    pct,
                ]
            )
            if b_mean is not None and t_mean is not None:
                if t_mean < b_mean:
                    wins["tuned"] += 1
                elif t_mean > b_mean:
                    wins["baseline"] += 1
                else:
                    wins["tie"] += 1

    widths = [len(h) for h in headers]
    for row in rows:
        for i, val in enumerate(row):
            widths[i] = max(widths[i], len(val))

    header_line = "  ".join(h.ljust(w) for h, w in zip(headers, widths))
    print(header_line)
    print("-" * len(header_line))
    for row in rows:
        print("  ".join(val.ljust(w) for val, w in zip(row, widths)))

    total = wins["tuned"] + wins["baseline"] + wins["tie"]
    print(
        f"\nVerdict ({horizon}): tuned wins {wins['tuned']}/{total} metric comparisons, "
        f"baseline wins {wins['baseline']}/{total}, ties {wins['tie']}/{total}"
    )
    return wins


def main() -> None:
    print(f"Reading results from {os.path.abspath(RESULTS_DIR)}")
    print("Higher reward / success / faster-to-threshold = better for tuned.\n")
    print("Lower wall-clock time = better for tuned.\n")

    total_wins = {"tuned": 0, "baseline": 0, "tie": 0}
    for horizon, groups in HORIZONS.items():
        wins = print_horizon_table(horizon, groups)
        for k in total_wins:
            total_wins[k] += wins[k]

    grand_total = sum(total_wins.values())
    print(f"\n{'=' * 72}")
    print(
        f"Overall: tuned wins {total_wins['tuned']}/{grand_total}, "
        f"baseline wins {total_wins['baseline']}/{grand_total}, "
        f"ties {total_wins['tie']}/{grand_total}"
    )
    print("\nNotes:")
    print("- HPO was optimized for eval_reward over 30-iter trials; short-horizon gains may not transfer.")
    print("- 30-iter: 6 baseline vs 3 tuned repeats; 200-iter: 1 run each (illustrative only).")
    print("- Run ./cluster/run.sh --compare for fresh matched baseline vs tuned measurements.")


if __name__ == "__main__":
    main()
