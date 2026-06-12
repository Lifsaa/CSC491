"""
PPO training on LunarLander-v3.

Examples:
  python src/train.py --workers 4 --name salif
  python src/train.py --workers 16 --name matrix --profile hpo --iterations 200 --seed 42
  python src/train.py --workers 4 --name matrix --profile baseline --cluster
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import time

os.environ["PYTHONUNBUFFERED"] = "1"

print("Loading libraries...")
import numpy as np
import ray
from ray.rllib.algorithms.ppo import PPOConfig

try:
    import torch

    CUDA_AVAILABLE = torch.cuda.is_available()
    GPU_NAME = torch.cuda.get_device_name(0) if CUDA_AVAILABLE else None
except Exception:
    CUDA_AVAILABLE = False
    GPU_NAME = None

print("Ready.\n")

ENVIRONMENT = "LunarLander-v3"
SUCCESS_THRESHOLD = 200
RESULTS_DIR = os.environ.get(
    "RESULTS_DIR", os.path.join(os.path.dirname(__file__), "..", "results")
)

DEFAULT_PPO_HPARAMS = {
    "lr": 3e-4,
    "gamma": 0.999,
    "lambda_": 0.98,
    "clip_param": 0.2,
    "entropy_coeff": 0.01,
    "num_epochs": 20,
    "fcnet_hiddens": [256, 256],
    "fcnet_activation": "tanh",
}

DISTRIBUTION_PROFILES = {
    "baseline": {
        "description": "Q1-style RLlib defaults (fixed implicit batch, no rollout override)",
        "train_batch_size": None,
        "minibatch_size": None,
        "rollout_fragment_length": None,
        "use_hpo_config": False,
        "evaluation": False,
    },
    "scaled": {
        "description": "Worker-scaled batch with fixed minibatch=256 (gen3/gen4)",
        "train_batch_size": "scaled",
        "minibatch_size": 256,
        "rollout_fragment_length": 200,
        "use_hpo_config": False,
        "evaluation": False,
    },
    "hpo": {
        "description": "Worker-scaled batch + scaled minibatch + per-worker HPO hyperparameters",
        "train_batch_size": "scaled",
        "minibatch_size": "scaled",
        "rollout_fragment_length": 200,
        "use_hpo_config": True,
        "evaluation": True,
    },
}


def load_ppo_hparams_from_config(config_path, num_workers):
    """Load per-worker PPO hyperparameters from configs/hpo_params.json."""
    if not config_path:
        return dict(DEFAULT_PPO_HPARAMS)

    path = config_path
    if not os.path.isabs(path):
        root = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
        path = os.path.normpath(os.path.join(root, path))

    if not os.path.isfile(path):
        print(f"Warning: config file not found at {path}, using built-in defaults.\n")
        return dict(DEFAULT_PPO_HPARAMS)

    with open(path) as f:
        data = json.load(f)

    by_workers = data.get("by_workers") or {}
    key = str(num_workers)
    entry = by_workers.get(key)
    if entry is None:
        print(f"Warning: no by_workers['{key}'] in {path}, using built-in defaults.\n")
        return dict(DEFAULT_PPO_HPARAMS)

    out = dict(DEFAULT_PPO_HPARAMS)
    for k in (
        "lr",
        "gamma",
        "lambda_",
        "clip_param",
        "entropy_coeff",
        "num_epochs",
        "fcnet_hiddens",
        "fcnet_activation",
    ):
        if k in entry and entry[k] is not None:
            out[k] = entry[k]
    out.pop("best_eval_reward", None)
    return out


def scaled_batch_sizes(num_workers: int) -> tuple[int, int]:
    train_batch_size = max(4000, 1000 * num_workers)
    minibatch_size = min(train_batch_size, 256 * num_workers)
    return train_batch_size, minibatch_size


def set_global_seed(seed: int | None) -> None:
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    if CUDA_AVAILABLE:
        torch.manual_seed(seed)


def get_hardware_info(use_cuda):
    import psutil

    info = {
        "os": f"{platform.system()} {platform.release()}",
        "cpu": platform.processor() or platform.machine(),
        "cpu_cores": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 1),
        "python": platform.python_version(),
        "cuda_available": CUDA_AVAILABLE,
        "using_cuda": use_cuda,
    }
    if GPU_NAME:
        info["gpu"] = GPU_NAME
    return info


def pick_output_path(workers, use_cuda, name, seed=None):
    run_dir = os.path.join(RESULTS_DIR, "runs", name)
    os.makedirs(run_dir, exist_ok=True)
    device_tag = "gpu" if use_cuda else "cpu"
    suffix = f"_seed{seed}" if seed is not None else ""
    return os.path.join(run_dir, f"{workers}w_{device_tag}_{name}{suffix}.json")


def extract_metrics(result):
    env_runners = result.get("env_runners", {})
    reward = (
        env_runners.get("episode_return_mean")
        or result.get("episode_reward_mean")
        or 0
    )
    episode_len = (
        env_runners.get("episode_len_mean")
        or result.get("episode_len_mean")
        or 0
    )
    episodes = env_runners.get("num_episodes") or result.get("episodes_total") or 0
    timesteps = result.get("num_env_steps_sampled") or 0

    evaluation = result.get("evaluation") or {}
    evaluation_env_runners = evaluation.get("env_runners") or {}
    eval_reward = (
        evaluation_env_runners.get("episode_return_mean")
        or evaluation.get("episode_reward_mean")
        or reward
    )
    return reward, episode_len, episodes, timesteps, eval_reward


def first_success_iteration(iterations: list[dict], threshold: float = SUCCESS_THRESHOLD) -> int | None:
    for row in iterations:
        if row.get("reward", float("-inf")) >= threshold:
            return row["iteration"]
    return None


def build_ppo_config(
    num_workers: int,
    num_gpus: int,
    profile_name: str,
    ppo_hparams: dict,
    seed: int | None,
    enable_evaluation: bool = True,
) -> PPOConfig:
    profile = DISTRIBUTION_PROFILES[profile_name]

    env_runner_kwargs = {"num_env_runners": num_workers}
    if profile["rollout_fragment_length"] is not None:
        env_runner_kwargs["rollout_fragment_length"] = profile["rollout_fragment_length"]

    training_kwargs = {
        "num_epochs": int(ppo_hparams["num_epochs"]),
        "lr": float(ppo_hparams["lr"]),
        "gamma": float(ppo_hparams["gamma"]),
        "lambda_": float(ppo_hparams["lambda_"]),
        "clip_param": float(ppo_hparams["clip_param"]),
        "entropy_coeff": float(ppo_hparams["entropy_coeff"]),
    }

    if profile["train_batch_size"] == "scaled":
        train_batch_size, minibatch_size = scaled_batch_sizes(num_workers)
        training_kwargs["train_batch_size"] = train_batch_size
        if profile["minibatch_size"] == "scaled":
            training_kwargs["minibatch_size"] = minibatch_size
        elif profile["minibatch_size"] is not None:
            training_kwargs["minibatch_size"] = profile["minibatch_size"]

    config = (
        PPOConfig()
        .environment(ENVIRONMENT)
        .env_runners(**env_runner_kwargs)
        .training(**training_kwargs)
        .rl_module(
            model_config_dict={
                "fcnet_hiddens": list(ppo_hparams["fcnet_hiddens"]),
                "fcnet_activation": str(ppo_hparams.get("fcnet_activation", "tanh")),
            }
        )
        .framework("torch")
        .resources(num_gpus=num_gpus)
    )
    if seed is not None:
        config = config.debugging(seed=seed)

    if profile["evaluation"] and enable_evaluation:
        config = config.evaluation(
            evaluation_interval=5,
            evaluation_num_env_runners=1,
            evaluation_duration=10,
            evaluation_config={"explore": False},
        )

    return config


def main():
    parser = argparse.ArgumentParser(description="Train PPO on LunarLander")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--name", type=str, required=True)
    parser.add_argument("--no-cuda", action="store_true")
    parser.add_argument("--cluster", action="store_true")
    parser.add_argument(
        "--profile",
        choices=sorted(DISTRIBUTION_PROFILES),
        default="scaled",
        help="distribution method (default: scaled)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="per-worker HPO JSON (default for profile=hpo: configs/hpo_params.json)",
    )
    parser.add_argument("--seed", type=int, default=None, help="random seed for reproducibility")
    parser.add_argument(
        "--no-evaluation",
        action="store_true",
        help="disable periodic eval rollouts (recommended for local Windows runs)",
    )
    args = parser.parse_args()

    profile = DISTRIBUTION_PROFILES[args.profile]
    hpo_config_path = args.config
    if profile["use_hpo_config"] and not hpo_config_path:
        hpo_config_path = "configs/hpo_params.json"

    num_workers = args.workers
    num_iterations = args.iterations
    use_cuda = CUDA_AVAILABLE and not args.no_cuda
    num_gpus = 1 if use_cuda else 0

    set_global_seed(args.seed)
    ppo_hparams = load_ppo_hparams_from_config(
        hpo_config_path if profile["use_hpo_config"] else None,
        num_workers,
    )

    train_batch_size, minibatch_size = scaled_batch_sizes(num_workers)
    output_file = pick_output_path(num_workers, use_cuda, args.name, args.seed)
    hw_info = get_hardware_info(use_cuda)

    print(f"Environment:  {ENVIRONMENT}")
    print(f"Profile:      {args.profile} — {profile['description']}")
    print(f"Workers:      {num_workers}")
    print(f"Iterations:   {num_iterations}")
    print(f"Seed:         {args.seed if args.seed is not None else '(none)'}")
    print(f"Device:       {'GPU (' + GPU_NAME + ')' if use_cuda else 'CPU'}")
    print(f"Output:       {output_file}")
    if profile["use_hpo_config"]:
        print(f"HPO config:   {hpo_config_path} (workers={num_workers})")
    if profile["train_batch_size"] == "scaled":
        print(f"Batch sizes:  train={train_batch_size}, minibatch={minibatch_size if profile['minibatch_size'] == 'scaled' else profile['minibatch_size']}")
    print("-" * 50)

    if args.cluster:
        ray.init(address="auto")
    else:
        ray.init()

    config = build_ppo_config(
        num_workers,
        num_gpus,
        args.profile,
        ppo_hparams,
        args.seed,
        enable_evaluation=not args.no_evaluation,
    )

    print("Building algorithm (takes ~30s)...")
    algo = config.build()
    print("Let's go.\n")

    start_time = time.time()
    results = []
    total_successes = 0

    for i in range(1, num_iterations + 1):
        iter_start = time.time()
        result = algo.train()
        iter_time = time.time() - iter_start

        reward, ep_len, episodes, timesteps, eval_reward = extract_metrics(result)
        is_successful = bool(reward >= SUCCESS_THRESHOLD)
        if is_successful:
            total_successes += 1

        results.append({
            "iteration": i,
            "reward": round(float(reward), 2),
            "episode_len": round(float(ep_len), 1),
            "episodes": int(episodes) if episodes else 0,
            "timesteps": int(timesteps),
            "iter_time_sec": round(iter_time, 1),
            "success": is_successful,
            "eval_reward": round(float(eval_reward), 2),
        })

        mark = "+" if is_successful else " "
        print(
            f"[{i:2d}/{num_iterations}] reward: {reward:7.1f}  "
            f"len: {ep_len:5.0f}  time: {iter_time:4.1f}s  {mark}"
        )

    total_time = time.time() - start_time
    rewards = [r["reward"] for r in results]
    lengths = [r["episode_len"] for r in results]
    solved_at = first_success_iteration(results)

    distribution = {
        "profile": args.profile,
        "description": profile["description"],
        "rollout_fragment_length": profile["rollout_fragment_length"],
        "train_batch_size": train_batch_size if profile["train_batch_size"] == "scaled" else None,
        "minibatch_size": (
            minibatch_size
            if profile["minibatch_size"] == "scaled"
            else profile["minibatch_size"]
        ),
        "evaluation_enabled": profile["evaluation"],
    }

    output = {
        "hardware": hw_info,
        "config": {
            "environment": ENVIRONMENT,
            "algorithm": "PPO",
            "num_workers": num_workers,
            "num_iterations": num_iterations,
            "num_gpus": num_gpus,
            "seed": args.seed,
            "distribution": distribution,
            "hpo_config_path": hpo_config_path if profile["use_hpo_config"] else None,
            "ppo_hyperparameters": {
                "lr": float(ppo_hparams["lr"]),
                "gamma": float(ppo_hparams["gamma"]),
                "lambda_": float(ppo_hparams["lambda_"]),
                "clip_param": float(ppo_hparams["clip_param"]),
                "entropy_coeff": float(ppo_hparams["entropy_coeff"]),
                "num_epochs": int(ppo_hparams["num_epochs"]),
                "fcnet_hiddens": list(ppo_hparams["fcnet_hiddens"]),
                "fcnet_activation": str(ppo_hparams.get("fcnet_activation", "tanh")),
            },
        },
        "summary": {
            "total_time_min": round(total_time / 60, 2),
            "final_reward": rewards[-1],
            "best_reward": max(rewards),
            "avg_reward": round(sum(rewards) / len(rewards), 2),
            "avg_episode_len": round(sum(lengths) / len(lengths), 1),
            "success_rate_pct": round((total_successes / num_iterations) * 100, 1),
            "first_success_iteration": solved_at,
        },
        "iterations": results,
    }

    with open(output_file, "w") as f:
        json.dump(output, f, indent=2)

    print("-" * 50)
    print(f"Finished in {output['summary']['total_time_min']} min")
    print(f"Final reward: {output['summary']['final_reward']}")
    print(f"Best reward:  {output['summary']['best_reward']}")
    if solved_at:
        print(f"Solved at:    iteration {solved_at} (reward >= {SUCCESS_THRESHOLD})")
    print(f"Saved to {output_file}")

    algo.stop()
    ray.shutdown()


if __name__ == "__main__":
    main()
