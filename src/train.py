"""
PPO training on LunarLander-v3.
Run with: python src/train.py --workers 2 --name salif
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
    Pattern: {workers}w_{gpu|cpu}_{name}.json
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    device_tag = "gpu" if use_cuda else "cpu"
    return os.path.join(RESULTS_DIR, f"{workers}w_{device_tag}_{name}.json")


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
    args = parser.parse_args()

    num_workers = args.workers
    num_iterations = args.iterations
    use_cuda = CUDA_AVAILABLE and not args.no_cuda
    num_gpus = 1 if use_cuda else 0

    # figure out where to save before we start
    output_file = pick_output_path(num_workers, use_cuda, args.name)
    hw_info = get_hardware_info(use_cuda)

    print(f"Environment:  {ENVIRONMENT}")
    print(f"Workers:      {num_workers}")
    print(f"Iterations:   {num_iterations}")
    print(f"Device:       {'GPU (' + GPU_NAME + ')' if use_cuda else 'CPU'}")
    print(f"Output:       {output_file}")
    print("-" * 50)

    if args.cluster:
        ray.init(address="auto")
    else:
        ray.init()

    config = (
        PPOConfig()
        .environment(ENVIRONMENT)
        .env_runners(num_env_runners=num_workers,
                    rollout_fragment_length=200)
        .training(
            train_batch_size=max(4000, 1000 * num_workers), #ensures we use all data collected
            minibatch_size=256, #splits to n small batches. higher n increases noise and improves generalization. lower n is more stable
            num_epochs=20, #reuses batch collected for n gradient update passes before discarding
            lr=3e-4, #learning rate
            gamma=0.999, # discount factor - looks for future rewards
            lambda_=0.98, #
            clip_param=0.2, #limits how drastic a policy could be changed per update
            entropy_coeff=0.01, #encourages exploration (prevents learning behaviors too early)
        )
        .rl_module(model_config_dict={
            "fcnet_hiddens": [256, 256],
            "fcnet_activation": "tanh" })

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



