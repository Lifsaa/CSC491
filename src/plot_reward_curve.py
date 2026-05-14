"""
Plot training / eval reward vs iteration from a results JSON file.

Usage:
  python src/plot_reward_curve.py <json_file>
  python src/plot_reward_curve.py 1w_cpu_long_test.json

If the path is not absolute, the script looks in results/ (or RESULTS_DIR).
"""

import argparse
import glob
import json
import os
import sys

RESULTS_DIR = os.environ.get(
    "RESULTS_DIR",
    os.path.join(os.path.dirname(__file__), "..", "results"),
)


def resolve_json_path(name_or_path: str) -> str:
    p = os.path.expanduser(name_or_path)
    if os.path.isabs(p) and os.path.isfile(p):
        return p
    if os.path.isfile(p):
        return os.path.abspath(p)
    in_results = os.path.join(RESULTS_DIR, os.path.basename(p))
    if os.path.isfile(in_results):
        return os.path.abspath(in_results)
    grouped_matches = sorted(
        glob.glob(os.path.join(RESULTS_DIR, "runs", "*", os.path.basename(p)))
    )
    if grouped_matches:
        return os.path.abspath(grouped_matches[0])
    raise FileNotFoundError(
        f"Could not find JSON file: {name_or_path!r} "
        f"(tried cwd, {in_results}, and grouped results)"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Plot reward curve from a training results JSON file."
    )
    parser.add_argument(
        "json_file",
        help="Results JSON filename (e.g. 1w_cpu_long_test.json) or path",
    )
    parser.add_argument(
        "-o",
        "--output",
        metavar="PATH",
        help="Save figure to this path instead of opening a window",
    )
    args = parser.parse_args()

    if args.output:
        import matplotlib

        matplotlib.use("Agg")

    path = resolve_json_path(args.json_file)
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    iterations = data.get("iterations")
    if not iterations:
        print("No 'iterations' array in JSON.", file=sys.stderr)
        sys.exit(1)

    xs = [row["iteration"] for row in iterations]
    rewards = [row.get("reward") for row in iterations]
    eval_rewards = [row.get("eval_reward") for row in iterations]

    import matplotlib.pyplot as plt

    config = data.get("config") or {}
    title_parts = [
        config.get("algorithm", ""),
        config.get("environment", ""),
    ]
    if config.get("num_workers") is not None:
        title_parts.append(f"{config['num_workers']} workers")
    title = " — ".join(p for p in title_parts if p) or os.path.basename(path)

    plt.figure(figsize=(10, 5))
    plt.plot(xs, rewards, label="episode_return_mean (train)", alpha=0.85)
    if any(v is not None for v in eval_rewards):
        plt.plot(xs, eval_rewards, label="eval_reward", alpha=0.85)
    plt.xlabel("Iteration")
    plt.ylabel("Reward")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if args.output:
        plt.savefig(args.output, dpi=150)
        print(f"Saved {args.output}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
