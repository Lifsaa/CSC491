"""
Compare worker scaling within one experiment run folder.

Usage:
  python src/compare_matrix.py matrix_baseline
  python src/compare_matrix.py matrix_hpo --workers 4 16
"""

from __future__ import annotations

import argparse
import json
import os
import sys

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
SUCCESS_THRESHOLD = 200


def load_run(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def time_to_iteration(data: dict, target_iter: int) -> float | None:
    elapsed = 0.0
    for row in data.get("iterations", []):
        elapsed += row.get("iter_time_sec", 0)
        if row["iteration"] >= target_iter:
            return round(elapsed / 60, 2)
    return None


def reward_at_iteration(data: dict, target_iter: int) -> float | None:
    for row in data.get("iterations", []):
        if row["iteration"] == target_iter:
            return row.get("reward")
    return None


def solved_iteration(data: dict) -> int | None:
    saved = data.get("summary", {}).get("first_success_iteration")
    if saved:
        return saved
    for row in data.get("iterations", []):
        if row.get("reward", float("-inf")) >= SUCCESS_THRESHOLD:
            return row["iteration"]
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare scaling within one run folder")
    parser.add_argument("run_name", help="folder under results/runs/, e.g. matrix_hpo")
    parser.add_argument(
        "--workers",
        type=int,
        nargs="+",
        default=None,
        help="worker counts to include (default: all found)",
    )
    args = parser.parse_args()

    run_dir = os.path.join(RESULTS_DIR, "runs", args.run_name)
    if not os.path.isdir(run_dir):
        print(f"ERROR: run folder not found: {run_dir}", file=sys.stderr)
        return 1

    rows = []
    for name in sorted(os.listdir(run_dir)):
        if not name.endswith(".json"):
            continue
        path = os.path.join(run_dir, name)
        data = load_run(path)
        workers = data.get("config", {}).get("num_workers")
        if args.workers and workers not in args.workers:
            continue

        summary = data.get("summary", {})
        dist = data.get("config", {}).get("distribution", {})
        profile = dist.get("profile", data.get("config", {}).get("hpo_config_path") and "hpo" or "?")

        rows.append({
            "workers": workers,
            "profile": profile,
            "iterations": data.get("config", {}).get("num_iterations"),
            "seed": data.get("config", {}).get("seed"),
            "time_min": summary.get("total_time_min"),
            "best": summary.get("best_reward"),
            "final": summary.get("final_reward"),
            "success_pct": summary.get("success_rate_pct"),
            "solved_at": solved_iteration(data),
            "file": name,
            "data": data,
        })

    if not rows:
        print(f"No matching JSON files in {run_dir}")
        return 1

    rows.sort(key=lambda r: r["workers"])

    print(f"Run: {args.run_name}")
    if rows[0]["profile"] != "?":
        print(f"Profile: {rows[0]['profile']}")
    print()

    headers = ["Workers", "Time (min)", "Best", "Final", "Success %", "Solved @ iter", "File"]
    table = []
    base_time = rows[0]["time_min"] if rows else None

    for r in rows:
        speedup = ""
        if base_time and r["time_min"]:
            speedup = f" ({r['time_min'] / base_time:.2f}x vs {rows[0]['workers']}w)"
        table.append([
            str(r["workers"]),
            f"{r['time_min']}{speedup}",
            str(r["best"]),
            str(r["final"]),
            str(r["success_pct"]),
            str(r["solved_at"] or "-"),
            r["file"],
        ])

    widths = [len(h) for h in headers]
    for row in table:
        for i, val in enumerate(row):
            widths[i] = max(widths[i], len(val))

    line = "  ".join(h.ljust(w) for h, w in zip(headers, widths))
    print(line)
    print("-" * len(line))
    for row in table:
        print("  ".join(val.ljust(w) for val, w in zip(row, widths)))

    # Equal-time checkpoint: compare reward at iteration where fastest run ends
    if len(rows) >= 2:
        ref = rows[0]
        ref_iters = ref["iterations"]
        checkpoint = min(ref_iters, max(r["iterations"] for r in rows if r["iterations"]))
        print(f"\nCheckpoint comparison at iteration {checkpoint}:")
        for r in rows:
            reward = reward_at_iteration(r["data"], checkpoint)
            elapsed = time_to_iteration(r["data"], checkpoint)
            print(
                f"  {r['workers']:2}w: reward={reward if reward is not None else '?':>7}  "
                f"elapsed={elapsed if elapsed is not None else '?'} min"
            )

        # 4w vs 16w headline if both present
        by_w = {r["workers"]: r for r in rows}
        if 4 in by_w and 16 in by_w:
            w4, w16 = by_w[4], by_w[16]
            print("\n4w vs 16w summary:")
            print(f"  4w:  best={w4['best']}, final={w4['final']}, time={w4['time_min']} min, solved@{w4['solved_at'] or '-'}")
            print(f"  16w: best={w16['best']}, final={w16['final']}, time={w16['time_min']} min, solved@{w16['solved_at'] or '-'}")
            cp_reward_4 = reward_at_iteration(w4["data"], checkpoint)
            cp_reward_16 = reward_at_iteration(w16["data"], checkpoint)
            if cp_reward_4 is not None and cp_reward_16 is not None:
                leader = "16w" if cp_reward_16 > cp_reward_4 else "4w"
                print(f"  At iter {checkpoint}: 4w={cp_reward_4:.1f}, 16w={cp_reward_16:.1f} -> {leader} ahead")

    return 0


if __name__ == "__main__":
    sys.exit(main())
