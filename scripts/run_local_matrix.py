"""
Run the Q2 comparison matrix locally (no Nautilus).

Usage:
  python scripts/run_local_matrix.py --profile hpo --workers 4 16 --iterations 30
  python scripts/run_local_matrix.py --all-profiles --workers 4 16 --iterations 30 --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
TRAIN = os.path.join(ROOT, "src", "train.py")
PROFILES = ("baseline", "scaled", "hpo")


def run_one(profile: str, workers: int, iterations: int, seed: int | None, name: str) -> int:
    run_name = f"{name}_{profile}"
    cmd = [
        sys.executable,
        TRAIN,
        "--workers",
        str(workers),
        "--name",
        run_name,
        "--iterations",
        str(iterations),
        "--profile",
        profile,
        "--no-cuda",
    ]
    if seed is not None:
        cmd.extend(["--seed", str(seed)])
    print(f"\n>>> {' '.join(cmd)}\n", flush=True)
    return subprocess.call(cmd, cwd=ROOT)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run local worker/profile matrix")
    parser.add_argument("--profile", choices=PROFILES, help="single profile to run")
    parser.add_argument("--all-profiles", action="store_true", help="run baseline, scaled, and hpo")
    parser.add_argument("--workers", type=int, nargs="+", default=[4, 16])
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--seeds", type=int, nargs="*", default=[None])
    parser.add_argument("--name", default="matrix", help="base run name prefix")
    args = parser.parse_args()

    if args.all_profiles:
        profiles = list(PROFILES)
    elif args.profile:
        profiles = [args.profile]
    else:
        parser.error("pass --profile or --all-profiles")
        return 2

    failures = 0
    for profile in profiles:
        for seed in args.seeds:
            for workers in args.workers:
                rc = run_one(profile, workers, args.iterations, seed, args.name)
                if rc != 0:
                    failures += 1

    print("\n--- compare each run folder ---")
    for profile in profiles:
        run_name = f"{args.name}_{profile}"
        subprocess.call(
            [sys.executable, os.path.join(ROOT, "src", "compare_matrix.py"), run_name, "--workers", *map(str, args.workers)],
            cwd=ROOT,
        )

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
