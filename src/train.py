"""
Training script for LunarLander using PPO.
Collects baseline metrics for distributed RL experiments.
"""

import time
import json
import os

os.environ["PYTHONUNBUFFERED"] = "1"

print("Loading libraries...")
import ray
from ray.rllib.algorithms.ppo import PPOConfig
print("Ready.\n")


# Training config
NUM_WORKERS = 1      # start with 1, bump up for distributed runs
NUM_ITERATIONS = 30  # enough to see the agent learn
ENVIRONMENT = "LunarLander-v3"

# LunarLander scoring: reward > 200 means a successful landing
SUCCESS_THRESHOLD = 200

# Output path (relative to project root)
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def extract_metrics(result):
    """Pull metrics from RLlib's result dict (handles API differences)."""
    env_runners = result.get("env_runners", {})
    
    reward = (
        env_runners.get("episode_return_mean") or
        result.get("episode_reward_mean") or
        0
    )
    
    episode_len = (
        env_runners.get("episode_len_mean") or
        result.get("episode_len_mean") or
        0
    )
    
    episodes = (
        env_runners.get("num_episodes") or
        result.get("episodes_total") or
        0
    )
    
    timesteps = result.get("num_env_steps_sampled") or 0
    
    return reward, episode_len, episodes, timesteps


def main():
    print(f"Environment: {ENVIRONMENT}")
    print(f"Workers: {NUM_WORKERS}")
    print(f"Iterations: {NUM_ITERATIONS}")
    print("-" * 40)
    
    # Fire up Ray
    ray.init()
    
    # Set up PPO
    config = (
        PPOConfig()
        .environment(ENVIRONMENT)
        .env_runners(num_env_runners=NUM_WORKERS)
        .framework("torch")
    )
    
    print("Building algorithm (takes ~30s)...")
    algo = config.build()
    print("Ready to train.\n")
    
    # Training loop
    start_time = time.time()
    results = []
    total_successes = 0
    total_episodes = 0
    
    for i in range(1, NUM_ITERATIONS + 1):
        iter_start = time.time()
        
        result = algo.train()
        
        iter_time = time.time() - iter_start
        reward, ep_len, episodes, timesteps = extract_metrics(result)
        
        # Track success rate (rough estimate based on mean reward)
        is_successful = bool(reward >= SUCCESS_THRESHOLD)  # cast to Python bool for JSON
        if is_successful:
            total_successes += 1
        total_episodes += episodes if episodes else 1
        
        success_rate = (total_successes / i) * 100  # % of iterations with good reward
        
        results.append({
            "iteration": i,
            "reward": round(float(reward), 2),
            "episode_len": round(float(ep_len), 1),
            "episodes": int(episodes) if episodes else 0,
            "timesteps": int(timesteps),
            "iter_time_sec": round(iter_time, 1),
            "success": is_successful,
        })
        
        # Progress update
        status = "✓" if is_successful else " "
        print(f"[{i:2d}/{NUM_ITERATIONS}] reward: {reward:7.1f}  len: {ep_len:5.0f}  time: {iter_time:4.1f}s  {status}")
    
    total_time = time.time() - start_time
    
    # Summary stats
    rewards = [r["reward"] for r in results]
    lengths = [r["episode_len"] for r in results]
    
    summary = {
        "config": {
            "environment": ENVIRONMENT,
            "num_workers": NUM_WORKERS,
            "num_iterations": NUM_ITERATIONS,
        },
        "results": {
            "total_time_min": round(total_time / 60, 2),
            "final_reward": rewards[-1],
            "best_reward": max(rewards),
            "avg_reward": round(sum(rewards) / len(rewards), 2),
            "avg_episode_len": round(sum(lengths) / len(lengths), 1),
            "success_rate_pct": round((total_successes / NUM_ITERATIONS) * 100, 1),
        },
        "iterations": results,
    }
    
    # Save to results folder
    os.makedirs(RESULTS_DIR, exist_ok=True)
    output_file = os.path.join(RESULTS_DIR, f"baseline_{NUM_WORKERS}worker.json")
    with open(output_file, "w") as f:
        json.dump(summary, f, indent=2)
    
    # Print summary
    print("-" * 40)
    print(f"Done in {summary['results']['total_time_min']} min")
    print(f"Final reward: {summary['results']['final_reward']}")
    print(f"Best reward:  {summary['results']['best_reward']}")
    print(f"Avg reward:   {summary['results']['avg_reward']}")
    print(f"Success rate: {summary['results']['success_rate_pct']}%")
    print(f"Results saved to {output_file}")
    
    # Cleanup
    algo.stop()
    ray.shutdown()


if __name__ == "__main__":
    main()
