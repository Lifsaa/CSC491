"""Rebuild configs/hpo_params.json from a completed HPO training run folder."""

from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR = os.path.join(ROOT, "results")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract per-worker hyperparameters from result JSONs into hpo_params.json"
    )
    parser.add_argument(
        "run_dir",
        help="Run folder under results/runs/, e.g. long_test(5)",
    )
    parser.add_argument(
        "--output",
        default=os.path.join(ROOT, "configs", "hpo_params.json"),
        help="Output path (default: configs/hpo_params.json)",
    )
    args = parser.parse_args()

    run_path = args.run_dir
    if not os.path.isabs(run_path):
        run_path = os.path.join(RESULTS_DIR, "runs", args.run_dir)

    if not os.path.isdir(run_path):
        print(f"ERROR: run folder not found: {run_path}", file=sys.stderr)
        return 1

    by_workers: dict[str, dict] = {}
    for name in sorted(os.listdir(run_path)):
        if not name.endswith(".json"):
            continue
        path = os.path.join(run_path, name)
        with open(path) as f:
            data = json.load(f)
        cfg = data.get("config", {})
        workers = cfg.get("num_workers")
        hp = cfg.get("ppo_hyperparameters")
        if workers is None or not hp:
            continue
        entry = {k: hp[k] for k in hp if k != "fcnet_activation"}
        entry["fcnet_activation"] = hp.get("fcnet_activation", "tanh")
        by_workers[str(workers)] = entry

    if not by_workers:
        print(f"ERROR: no worker JSONs with ppo_hyperparameters in {run_path}", file=sys.stderr)
        return 1

    out = {
        "metric": "eval_reward",
        "source_run": os.path.relpath(run_path, ROOT).replace("\\", "/"),
        "by_workers": by_workers,
    }

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)

    print(f"Wrote {len(by_workers)} worker entries to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
