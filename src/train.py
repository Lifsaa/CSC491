"""
PPO training on LunarLander-v3.
Run with: python src/train.py --workers 2 --name local-baseline
Results go to results/ as self-contained JSON files.
"""

import argparse
import json
import os
import platform
import time

os.environ["PYTHONUNBUFFERED"] = "1"

print("Loading libraries...")
import ray
from ray.rllib.algorithms.ppo import PPOConfig

# try to grab GPU info if torch is around
try:
    import torch
    CUDA_AVAILABLE = torch.cuda.is_available()
    GPU_NAME = torch.cuda.get_device_name(0) if CUDA_AVAILABLE else None
except Exception:
    CUDA_AVAILABLE = False
    GPU_NAME = None

print("Ready.\n")

ENVIRONMENT = "LunarLander-v3"
SUCCESS_THRESHOLD = 200  # reward > 200 = successful landing
RESULTS_DIR = os.environ.get("RESULTS_DIR",
              os.path.join(os.path.dirname(__file__), "..", "results"))

# Defaults when no --config or missing entry for this worker count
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


def load_ppo_hparams_from_config(config_path, num_workers):
    """
    Load per-worker PPO hyperparameters from configs/hpo_params.json (or custom path).
    Expects top-level 'by_workers' dict keyed by str(worker_count).
    """
    if not config_path:
        return dict(DEFAULT_PPO_HPARAMS)

    path = config_path
    if not os.path.isabs(path):
        root = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
        path = os.path.normpath(os.path.join(root, path))

    if not os.path.isfile(path):
        print(f"Warning: config file not found at {path}, using built-in defaults.\n")
        return dict(DEFAULT_PPO_HPARAMS)

    with open(path, "r") as f:
        data = json.load(f)

    by_workers = data.get("by_workers") or {}
    key = str(num_workers)
    entry = by_workers.get(key)
    if entry is None:
        print(
            f"Warning: no by_workers['{key}'] in {path}, using built-in defaults.\n"
        )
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
    # Do not copy tuning metadata into training dict
    out.pop("best_eval_reward", None)
    return out


def get_hardware_info(use_cuda):
    """Grab whatever hardware info we can. Saved in the JSON so results are self-documenting."""
    import psutil  # should already be installed with ray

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


def pick_output_path(workers, use_cuda, name):
    """
    Name the output file so everyone's results coexist.
    Pattern: results/runs/{name}/{workers}w_{gpu|cpu}_{name}.json
    """
    run_dir = os.path.join(RESULTS_DIR, "runs", name)
    os.makedirs(run_dir, exist_ok=True)
    device_tag = "gpu" if use_cuda else "cpu"
    return os.path.join(run_dir, f"{workers}w_{device_tag}_{name}.json")


def extract_metrics(result):
    """Pull metrics from RLlib's result dict. Handles different API versions."""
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
    episodes = (
        env_runners.get("num_episodes")
        or result.get("episodes_total")
        or 0
    )
    timesteps = result.get("num_env_steps_sampled") or 0

    evaluation = result.get("evaluation") or {}
    evaluation_env_runners = evaluation.get("env_runners") or {}
    eval_reward = (
        evaluation_env_runners.get("episode_return_mean")
        or evaluation.get("episode_reward_mean")
        or reward
    )

    return reward, episode_len, episodes, timesteps, eval_reward


def main():
    parser = argparse.ArgumentParser(description="Train PPO on LunarLander")
    parser.add_argument("--workers", type=int, default=1,
                        help="number of parallel workers (default: 1)")
    parser.add_argument("--iterations", type=int, default=30,
                        help="training iterations (default: 30)")
    parser.add_argument("--name", type=str, required=True,
                        help="your name (used in the output filename)")
    parser.add_argument("--no-cuda", action="store_true",
                        help="force CPU even if GPU is available")
    parser.add_argument("--cluster", action="store_true",
                        help="connect to existing Ray cluster (for Nautilus)")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="JSON from HPO (by_workers); e.g. configs/hpo_params.json",
    )
    args = parser.parse_args()

    num_workers = args.workers
    num_iterations = args.iterations
    use_cuda = CUDA_AVAILABLE and not args.no_cuda
    num_gpus = 1 if use_cuda else 0

    ppo_hparams = load_ppo_hparams_from_config(args.config, num_workers)

    # figure out where to save before we start
    output_file = pick_output_path(num_workers, use_cuda, args.name)
    hw_info = get_hardware_info(use_cuda)

    print(f"Environment:  {ENVIRONMENT}")
    print(f"Workers:      {num_workers}")
    print(f"Iterations:   {num_iterations}")
    print(f"Device:       {'GPU (' + GPU_NAME + ')' if use_cuda else 'CPU'}")
    print(f"Output:       {output_file}")
    if args.config:
        print(f"HPO config:   {args.config} (workers={num_workers})")
    print("-" * 50)

    if args.cluster:
        ray.init(address="auto")
    else:
        ray.init()

    train_batch_size=max(4000, 1000 * num_workers) #ensures we use all data collected
    minibatch_size=min(train_batch_size, 256 * num_workers) #splits to n small batches. higher n increases noise and improves generalization. lower n is more stable


    config = (
        PPOConfig()
        .environment(ENVIRONMENT)
        .env_runners(num_env_runners=num_workers,
                    rollout_fragment_length=200)
        
        .training(
            train_batch_size=train_batch_size, #ensures we use all data collected
            minibatch_size=minibatch_size, #splits to n small batches. higher n increases noise and improves generalization. lower n is more stable
            num_epochs=int(ppo_hparams["num_epochs"]),
            lr=float(ppo_hparams["lr"]),
            gamma=float(ppo_hparams["gamma"]),
            lambda_=float(ppo_hparams["lambda_"]),
            clip_param=float(ppo_hparams["clip_param"]),
            entropy_coeff=float(ppo_hparams["entropy_coeff"]),
        )
        .rl_module(model_config_dict={
            "fcnet_hiddens": list(ppo_hparams["fcnet_hiddens"]),
            "fcnet_activation": str(ppo_hparams.get("fcnet_activation", "tanh")),
        })

        .evaluation(evaluation_interval=5,
            evaluation_num_env_runners=1,
            evaluation_duration=10,
            evaluation_config={"explore": False})
        .framework("torch")
        .resources(num_gpus=num_gpus)
    )

    print("Building algorithm (takes ~30s)...")
    algo = config.build()
    print("Let's go.\n")

    # training loop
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
            "eval_reward": eval_reward,
        })

        mark = "+" if is_successful else " "
        print(f"[{i:2d}/{num_iterations}] reward: {reward:7.1f}  "
              f"len: {ep_len:5.0f}  time: {iter_time:4.1f}s  {mark}")

    total_time = time.time() - start_time

    # put it all together
    rewards = [r["reward"] for r in results]
    lengths = [r["episode_len"] for r in results]

    output = {
        "hardware": hw_info,
        "config": {
            "environment": ENVIRONMENT,
            "algorithm": "PPO",
            "num_workers": num_workers,
            "num_iterations": num_iterations,
            "num_gpus": num_gpus,
            "hpo_config_path": args.config,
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
        },
        "iterations": results,
    }

    with open(output_file, "w") as f:
        json.dump(output, f, indent=2)

    # done
    print("-" * 50)
    print(f"Finished in {output['summary']['total_time_min']} min")
    print(f"Final reward: {output['summary']['final_reward']}")
    print(f"Best reward:  {output['summary']['best_reward']}")
    print(f"Avg reward:   {output['summary']['avg_reward']}")
    print(f"Success rate: {output['summary']['success_rate_pct']}%")
    print(f"Saved to {output_file}")

    algo.stop()
    ray.shutdown()


if __name__ == "__main__":
    main()



