"""
Reads result JSONs from results/ and prints a summary table.

Usage:
  python src/compare.py
  python src/compare.py --run matrix_hpo
"""

import argparse
import json
import glob
import os

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def load_results(run_name=None):
    """Load training result JSON files from flat and grouped layouts."""
    if run_name:
        patterns = [os.path.join(RESULTS_DIR, "runs", run_name, "[0-9]*w_*.json")]
    else:
        patterns = [
            os.path.join(RESULTS_DIR, "[0-9]*w_*.json"),
            os.path.join(RESULTS_DIR, "runs", "*", "[0-9]*w_*.json"),
        ]
    files = sorted({path for pattern in patterns for path in glob.glob(pattern)})
    runs = []

    for path in files:
        try:
            with open(path) as f:
                data = json.load(f)
            dist = data.get("config", {}).get("distribution", {})
            profile = dist.get("profile", "-")
            runs.append({
                "file": os.path.relpath(path, RESULTS_DIR),
                "workers": data.get("config", {}).get("num_workers", "?"),
                "profile": profile,
                "device": "GPU" if data.get("config", {}).get("num_gpus", 0) > 0 else "CPU",
                "hardware": data.get("hardware", {}).get("cpu", "unknown"),
                "gpu": data.get("hardware", {}).get("gpu", "-"),
                "time_min": data.get("summary", data.get("results", {})).get("total_time_min", "?"),
                "avg_reward": data.get("summary", data.get("results", {})).get("avg_reward", "?"),
                "best_reward": data.get("summary", data.get("results", {})).get("best_reward", "?"),
                "final_reward": data.get("summary", data.get("results", {})).get("final_reward", "?"),
                "success_pct": data.get("summary", data.get("results", {})).get("success_rate_pct", "?"),
            })
        except (json.JSONDecodeError, KeyError) as e:
            print(f"  skipping {path}: {e}")

    return runs


def print_table(runs):
    """Print a readable summary table."""
    if not runs:
        print("No result files found in results/")
        return

    # column widths
    headers = ["File", "Workers", "Profile", "Device", "Time (min)", "Best", "Final", "Success %"]
    rows = []
    for r in runs:
        rows.append([
            r["file"],
            str(r["workers"]),
            r["profile"],
            r["device"],
            str(r["time_min"]),
            str(r["best_reward"]),
            str(r["final_reward"]),
            str(r["success_pct"]),
        ])

    # figure out column widths
    widths = [len(h) for h in headers]
    for row in rows:
        for i, val in enumerate(row):
            widths[i] = max(widths[i], len(val))

    # print it
    header_line = "  ".join(h.ljust(w) for h, w in zip(headers, widths))
    print(header_line)
    print("-" * len(header_line))
    for row in rows:
        print("  ".join(val.ljust(w) for val, w in zip(row, widths)))

    print(f"\n{len(runs)} result(s) found.")


def main():
    parser = argparse.ArgumentParser(description="Compare training result JSONs")
    parser.add_argument("--run", help="filter to results/runs/RUN_NAME/")
    args = parser.parse_args()

    label = f"results/runs/{args.run}" if args.run else os.path.abspath(RESULTS_DIR)
    print(f"Reading results from {label}\n")
    runs = load_results(args.run)
    print_table(runs)


if __name__ == "__main__":
    main()
