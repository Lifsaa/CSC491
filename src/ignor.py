"""
Ray Tune hyperparameter search for PPO on LunarLander-v3.

Modes:
  asha       — random search + ASHAScheduler (early stopping on eval_reward).
  bayes      — Bayesian-style search via Optuna TPESampler + FIFO (full runs).
  bayes_asha — Optuna TPE + ASHAScheduler.

Each training iteration reports ``eval_reward`` (from RLlib evaluation when
available, else training return mean) so ASHA can prune based on learning
curve quality. Ray 2.53+ removed ``ray.tune.search.skopt``; Optuna TPE is used
for the Bayesian component.

Example:
  python src/tune_hpo.py --mode bayes_asha --name trial1 --num-samples 8 \\
      --max-iterations 30 --grace-period 5 --workers 2

Writes ``results/hpo_{mode}_{workers}w_{cpu|gpu}_{name}.json`` (per worker count).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

os.environ.setdefault("PYTHONUNBUFFERED", "1")

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import optuna
import ray
from ray import tune
from ray.tune import RunConfig, TuneConfig, Tuner
from ray.tune.schedulers import ASHAScheduler, FIFOScheduler
from ray.tune.search import ConcurrencyLimiter
from ray.tune.search.optuna import OptunaSearch

from train import (
    CUDA_AVAILABLE,
    ENVIRONMENT,
    RESULTS_DIR,
    build_ppo_config,
    default_hparams,
    extract_metrics,
    GPU_NAME,
)

TUNE_PARAM_KEYS = (
    "lr",
    "gamma",
    "lambda_",
    "clip_param",
    "entropy_coeff",
    "num_epochs",
    "fcnet_hiddens",
)


def build_param_space():
    return {
        "lr": tune.loguniform(1e-5, 3e-3),
        "gamma": tune.uniform(0.995, 0.9999),
        "lambda_": tune.uniform(0.92, 0.999),
        "clip_param": tune.uniform(0.1, 0.3),
        "entropy_coeff": tune.loguniform(1e-4, 0.05),
        "num_epochs": tune.choice([10, 15, 20, 30]),
        "fcnet_hiddens": tune.choice(
            [[128, 128], [256, 256], [256, 128], [256, 256, 128]]
        ),
    }


def ppo_tune_trainable(config):
    """One Tune trial: build PPO, train up to max_iterations, report eval_reward each step."""
    num_workers = int(config["num_workers"])
    num_gpus = int(config["num_gpus"])
    max_iterations = int(config["max_iterations"])

    hparams = {k: config[k] for k in TUNE_PARAM_KEYS}
    merged = default_hparams(num_workers)
    merged.update(hparams)
    merged["fcnet_hiddens"] = list(merged["fcnet_hiddens"])

    cfg = build_ppo_config(num_workers, num_gpus, merged)
    algo = cfg.build()
    try:
        for _ in range(1, max_iterations + 1):
            result = algo.train()
            reward, _, _, _, eval_reward = extract_metrics(result)
            try:
                er = float(eval_reward)
            except (TypeError, ValueError):
                er = float(reward)
            if math.isnan(er) or math.isinf(er):
                er = float(reward)
            tune.report({"eval_reward": er})
    finally:
        algo.stop()


def pick_hpo_output_path(mode: str, use_cuda: bool, name: str, workers: int) -> str:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    device_tag = "gpu" if use_cuda else "cpu"
    return os.path.join(
        RESULTS_DIR, f"hpo_{mode}_{workers}w_{device_tag}_{name}.json"
    )


def _make_search_alg(seed: int | None) -> OptunaSearch:
    sampler = optuna.samplers.TPESampler(seed=seed)
    # metric / mode come from TuneConfig (required for Optuna + schedulers).
    return OptunaSearch(sampler=sampler)


def main():
    parser = argparse.ArgumentParser(description="Ray Tune HPO for PPO / LunarLander")
    parser.add_argument(
        "--mode",
        choices=("asha", "bayes", "bayes_asha"),
        required=True,
        help="asha: random + ASHA; bayes: Optuna TPE + FIFO; bayes_asha: TPE + ASHA",
    )
    parser.add_argument("--num-samples", type=int, default=16, help="number of trials")
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=50,
        help="max PPO iterations per trial (ASHA max_t / full run length)",
    )
    parser.add_argument(
        "--grace-period",
        type=int,
        default=5,
        help="ASHA: minimum training iterations before a trial can be stopped",
    )
    parser.add_argument(
        "--reduction-factor",
        type=float,
        default=2.0,
        help="ASHA reduction factor (halving aggressiveness)",
    )
    parser.add_argument("--workers", type=int, default=1, help="RLlib env runners per trial")
    parser.add_argument("--name", type=str, required=True, help="output JSON basename tag")
    parser.add_argument("--no-cuda", action="store_true", help="force CPU even if GPU exists")
    parser.add_argument(
        "--cluster", action="store_true", help="connect to existing Ray cluster"
    )
    parser.add_argument("--seed", type=int, default=None, help="RNG seed for Optuna TPE")
    parser.add_argument(
        "--max-concurrent-trials",
        type=int,
        default=None,
        help="cap parallel Tune trials (recommended on small clusters when workers is high)",
    )
    args = parser.parse_args()

    use_cuda = CUDA_AVAILABLE and not args.no_cuda
    num_gpus = 1 if use_cuda else 0

    if args.cluster:
        ray.init(address="auto")
    else:
        ray.init()

    param_space = {
        **build_param_space(),
        "num_workers": args.workers,
        "num_gpus": num_gpus,
        "max_iterations": args.max_iterations,
    }

    metric = "eval_reward"
    mode = "max"

    if args.mode == "asha":
        search_alg = None
        # metric / mode only on TuneConfig — duplicate args raise in Ray 2.53+.
        scheduler = ASHAScheduler(
            max_t=args.max_iterations,
            grace_period=min(args.grace_period, args.max_iterations),
            reduction_factor=args.reduction_factor,
        )
    elif args.mode == "bayes":
        search_alg = _make_search_alg(args.seed)
        scheduler = FIFOScheduler()
    else:
        search_alg = _make_search_alg(args.seed)
        scheduler = ASHAScheduler(
            max_t=args.max_iterations,
            grace_period=min(args.grace_period, args.max_iterations),
            reduction_factor=args.reduction_factor,
        )

    if search_alg is not None and args.max_concurrent_trials is not None:
        search_alg = ConcurrencyLimiter(
            search_alg, max_concurrent=args.max_concurrent_trials
        )

    # RLlib needs CPUs for the learner, each env runner, and eval workers; too few
    # CPUs per Tune trial causes placement_group bundle index errors.
    cpus_per_trial = 2
    trainable = tune.with_resources(
        ppo_tune_trainable,
        resources={"CPU": cpus_per_trial, "GPU": num_gpus},
    )

    storage_path = os.path.join(RESULTS_DIR, "ray_tune")
    # Include workers so repeated Nautilus loop invocations do not collide in Ray storage.
    run_name = f"{args.mode}_{args.workers}w_{args.name}"

    tune_seed = args.seed
    tune_cfg_kwargs = dict(
        metric=metric,
        mode=mode,
        num_samples=args.num_samples,
        scheduler=scheduler,
        search_alg=search_alg,
    )
    if tune_seed is not None:
        tune_cfg_kwargs["seed"] = tune_seed
    if args.max_concurrent_trials is not None:
        tune_cfg_kwargs["max_concurrent_trials"] = args.max_concurrent_trials

    tuner = Tuner(
        trainable,
        param_space=param_space,
        tune_config=TuneConfig(**tune_cfg_kwargs),
        run_config=RunConfig(
            name=run_name,
            storage_path=storage_path,
        ),
    )

    print(f"Environment: {ENVIRONMENT}")
    print(f"Mode:        {args.mode}")
    print(f"Workers:     {args.workers}")
    print(f"GPU:         {num_gpus} ({GPU_NAME or 'n/a'})")
    print(f"Trials:      {args.num_samples} x up to {args.max_iterations} PPO iters")
    print(f"Ray storage: {storage_path} / {run_name}")
    print("-" * 50)

    results = tuner.fit()
    best = results.get_best_result(metric, mode, filter_nan_and_inf=True)
    if best.metrics is None or best.metrics.get(metric) is None:
        print("ERROR: no trial completed successfully; see Ray output above.")
        ray.shutdown()
        sys.exit(1)

    best_hp = {k: best.config.get(k) for k in TUNE_PARAM_KEYS}
    # JSON-serialize fcnet lists
    for k, v in list(best_hp.items()):
        if k == "fcnet_hiddens" and v is not None:
            best_hp[k] = list(v)

    out_path = pick_hpo_output_path(args.mode, use_cuda, args.name, args.workers)
    payload = {
        "environment": ENVIRONMENT,
        "hpo_mode": args.mode,
        "metric": metric,
        "metric_mode": mode,
        "best_eval_reward": best.metrics.get(metric),
        "best_hyperparameters": best_hp,
        "best_trial_local_path": getattr(best, "path", None),
        "experiment_path": getattr(results, "experiment_path", None),
        "num_samples": args.num_samples,
        "max_iterations": args.max_iterations,
        "workers": args.workers,
        "num_gpus": num_gpus,
    }

    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    print("-" * 50)
    print(f"Best {metric}: {payload['best_eval_reward']}")
    print(f"Best hparams: {json.dumps(best_hp, indent=2)}")
    print(f"Saved summary to {out_path}")

    ray.shutdown()


if __name__ == "__main__":
    main()
