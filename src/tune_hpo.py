"""
Optuna TPE + MedianPruner hyperparameter search for PPO on LunarLander-v3.
Run on cluster head: python /tmp/tune_hpo.py --cluster --workers 1 2 4 8 16
Writes configs/hpo_params.json with best params per worker count.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

os.environ["PYTHONUNBUFFERED"] = "1"

ENVIRONMENT = "LunarLander-v3"

# Architectures as index -> list (Optuna categorical lists are awkward in params dict)
FCNET_ARCHS = [
    [64, 64],
    [128, 128],
    [256, 256],
    [256, 256, 128],
]


#uses evaluation reward as a metric of sucess
#pulls the value out of rlib training result dictionary 
def extract_metrics(result):
    """Same shape as train.py — RLlib result dict."""
    env_runners = result.get("env_runners", {})
    reward = (
        env_runners.get("episode_return_mean")
        or result.get("episode_reward_mean")
        or 0
    )
    evaluation = result.get("evaluation") or {}
    evaluation_env_runners = evaluation.get("env_runners") or {}
    eval_reward = (
        evaluation_env_runners.get("episode_return_mean")
        or evaluation.get("episode_reward_mean")
        or reward
    )
    try:
        eval_reward = float(eval_reward)
    except (TypeError, ValueError):
        eval_reward = float(reward)
    return reward, eval_reward


def _default_config_path():
    root = os.path.join(os.path.dirname(__file__), "..")
    return os.path.normpath(os.path.join(root, "configs", "hpo_params.json"))


def load_or_init_state(path: str) -> dict:
    if os.path.isfile(path):
        with open(path, "r") as f:
            return json.load(f)
    return {
        "metric": "eval_reward",
        "n_trials": None,
        "max_iters": None,
        "by_workers": {},
    }


def save_state(path: str, state: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(state, f, indent=2)


#build the config per trial 
def build_ppo_config(num_workers: int, hp: dict, num_gpus: int):
    from ray.rllib.algorithms.ppo import PPOConfig

    train_batch_size = max(4000, 1000 * num_workers)
    minibatch_size = min(train_batch_size, 256 * num_workers)

    return (
        PPOConfig()
        .environment(ENVIRONMENT)
        .env_runners(
            num_env_runners=num_workers,
            rollout_fragment_length=200,
        )
        .training(
            train_batch_size=train_batch_size,
            minibatch_size=minibatch_size,
            num_epochs=int(hp["num_epochs"]),
            lr=float(hp["lr"]),
            gamma=float(hp["gamma"]),
            lambda_=float(hp["lambda_"]),
            clip_param=float(hp["clip_param"]),
            entropy_coeff=float(hp["entropy_coeff"]),
        )
        .rl_module(
            model_config_dict={
                "fcnet_hiddens": list(hp["fcnet_hiddens"]),
                "fcnet_activation": "tanh",
            }
        )
        .evaluation(
            evaluation_interval=5,
            evaluation_num_env_runners=1,
            evaluation_duration=10,
            evaluation_config={"explore": False},
        )
        .framework("torch")
        .resources(num_gpus=num_gpus)
    )

#tuning function 
def run_study_for_workers(
    num_workers: int,
    n_trials: int,
    max_iters: int,
    cluster: bool,
    use_cuda: bool,
    config_path: str,
    global_state: dict,
) -> None:
    import optuna
    import optuna.pruners
    import optuna.samplers
    import ray

    try:
        import torch

        cuda_ok = torch.cuda.is_available() and use_cuda
    except Exception:
        cuda_ok = False
    num_gpus = 1 if cuda_ok else 0

    if cluster:
        ray.init(address="auto")
    else:
        ray.init()

    sampler = optuna.samplers.TPESampler(seed=0, n_startup_trials=5)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5)
    study = optuna.create_study(
        direction="maximize",
        study_name=f"ppo_lunar_w{num_workers}",
        sampler=sampler,
        pruner=pruner,
    )

    #Optuna will run this every trial and samples different values 
    def objective(trial: optuna.Trial) -> float:
        lr = trial.suggest_float("lr", 1e-5, 1e-3, log=True)
        gamma = trial.suggest_float("gamma", 0.95, 0.999)
        lambda_ = trial.suggest_float("lambda_", 0.9, 1.0)
        clip_param = trial.suggest_float("clip_param", 0.1, 0.3)
        entropy_coeff = trial.suggest_float("entropy_coeff", 1e-4, 1e-1, log=True)
        num_epochs = trial.suggest_categorical("num_epochs", [10, 15, 20, 30])
        arch_idx = trial.suggest_int("fcnet_arch_idx", 0, len(FCNET_ARCHS) - 1)
        fcnet_hiddens = list(FCNET_ARCHS[arch_idx])

        hp = {
            "lr": lr,
            "gamma": gamma,
            "lambda_": lambda_,
            "clip_param": clip_param,
            "entropy_coeff": entropy_coeff,
            "num_epochs": num_epochs,
            "fcnet_hiddens": fcnet_hiddens,
        }

        config = build_ppo_config(num_workers, hp, num_gpus)
        algo = None
        last_eval = float("-inf")
        try:
            algo = config.build()
            for i in range(1, max_iters + 1):
                result = algo.train()
                _, eval_reward = extract_metrics(result)
                last_eval = float(eval_reward)
                trial.report(last_eval, step=i)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            return last_eval
        finally:
            if algo is not None:
                algo.stop()

    try:
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    finally:
        if ray.is_initialized():
            ray.shutdown()

    if not study.trials:
        raise RuntimeError(f"No trials completed for num_workers={num_workers}")
    #grabs best trial 
    best = study.best_trial
    best_hp = {
        "lr": float(best.params["lr"]),
        "gamma": float(best.params["gamma"]),
        "lambda_": float(best.params["lambda_"]),
        "clip_param": float(best.params["clip_param"]),
        "entropy_coeff": float(best.params["entropy_coeff"]),
        "num_epochs": int(best.params["num_epochs"]),
        "fcnet_hiddens": list(FCNET_ARCHS[int(best.params["fcnet_arch_idx"])]),
        "best_eval_reward": float(best.value) if best.value is not None else None,
    }

    global_state["n_trials"] = n_trials
    global_state["max_iters"] = max_iters
    global_state["by_workers"][str(num_workers)] = best_hp
    save_state(config_path, global_state)
    print(
        f"[workers={num_workers}] best eval_reward={best_hp['best_eval_reward']} "
        f"saved to {config_path}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Optuna TPE HPO for PPO LunarLander")
    parser.add_argument(
        "--workers",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8, 16],
        help="worker counts to tune (default: 1 2 4 8 16)",
    )
    parser.add_argument("--n-trials", type=int, default=30, help="Optuna trials per worker count")
    parser.add_argument("--max-iters", type=int, default=30, help="max training iters per trial")
    parser.add_argument(
        "--config-path",
        type=str,
        default=None,
        help="output JSON path (default: configs/hpo_params.json under repo root)",
    )
    parser.add_argument("--cluster", action="store_true", help="ray.init(address='auto')")
    parser.add_argument(
        "--no-cuda",
        action="store_true",
        help="force CPU even if GPU available",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="hpo",
        help="optional label for logging (not written to JSON)",
    )
    args = parser.parse_args()
    _ = args.name  # reserved for future use / CLI parity with train.py

    config_path = args.config_path or _default_config_path()
    if not os.path.isabs(config_path):
        root = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
        config_path = os.path.normpath(os.path.join(root, config_path))

    use_cuda = not args.no_cuda
    state = load_or_init_state(config_path)
    state.setdefault("by_workers", {})
    state["metric"] = "eval_reward"
    state["n_trials"] = args.n_trials
    state["max_iters"] = args.max_iters

    for w in args.workers:
        print(f"\n=== Tuning num_workers={w} ({args.n_trials} trials, {args.max_iters} iters/trial) ===\n", flush=True)
        run_study_for_workers(
            num_workers=w,
            n_trials=args.n_trials,
            max_iters=args.max_iters,
            cluster=args.cluster,
            use_cuda=use_cuda,
            config_path=config_path,
            global_state=state,
        )

    print(f"\nDone. Full config: {config_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
