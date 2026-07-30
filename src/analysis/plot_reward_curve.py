"""
Plot training / eval reward vs iteration from one or more results JSON files.

Usage:
  python src/analysis/plot_reward_curve.py <json_file> [<json_file> ...]

If the path is not absolute, the script looks under results/ (or RESULTS_DIR).
"""

import argparse
import glob
import json
import os
import sys

RESULTS_DIR = os.environ.get(
    "RESULTS_DIR",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "results")),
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
        glob.glob(
            os.path.join(RESULTS_DIR, "**", os.path.basename(p)),
            recursive=True,
        )
    )
    if grouped_matches:
        return os.path.abspath(grouped_matches[0])
    raise FileNotFoundError(
        f"Could not find JSON file: {name_or_path!r} "
        f"(tried cwd, {in_results}, and grouped results)"
    )


def output_path_for_index(base_output: str, total: int, idx: int, src_path: str) -> str:
    if total == 1:
        return base_output
    root, ext = os.path.splitext(base_output)
    ext = ext or ".png"
    src_stem = os.path.splitext(os.path.basename(src_path))[0]
    return f"{root}_{idx + 1}_{src_stem}{ext}"


def main():
    parser = argparse.ArgumentParser(
        description="Plot reward curve(s) from training results JSON files."
    )
    parser.add_argument(
        "json_files",
        nargs="+",
        help="One or more result JSON filenames/paths",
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

    import matplotlib.pyplot as plt

    resolved_paths = [resolve_json_path(name) for name in args.json_files]

    for idx, path in enumerate(resolved_paths):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        iterations = data.get("iterations")
        if not iterations:
            print(f"No 'iterations' array in JSON: {path}", file=sys.stderr)
            sys.exit(1)

        xs = [row["iteration"] for row in iterations]
        rewards = [row.get("reward") for row in iterations]
        eval_rewards = [row.get("eval_reward") for row in iterations]

        config = data.get("config") or {}
        title_parts = [
            config.get("algorithm", ""),
            config.get("environment", ""),
        ]
        if config.get("num_workers") is not None:
            title_parts.append(f"{config['num_workers']} workers")
        title = " — ".join(p for p in title_parts if p) or os.path.basename(path)

        fig = plt.figure(figsize=(10, 5))
        fig.canvas.manager.set_window_title(os.path.basename(path))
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
            out_path = output_path_for_index(args.output, len(resolved_paths), idx, path)
            plt.savefig(out_path, dpi=150)
            print(f"Saved {out_path}")

    if not args.output:
        plt.show()


if __name__ == "__main__":
    main()
