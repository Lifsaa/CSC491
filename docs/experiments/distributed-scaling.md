# Distributed scaling on NRP Nautilus

**Date**: March 2026

---

## Objective

Measure how scaling from 1 to 16 distributed workers affects PPO training speed and learning quality on LunarLander-v3.

---

## Cluster setup

| Component | Spec |
|-----------|------|
| Platform | NRP Nautilus (Kubernetes) |
| Head Pod | 2 CPU, 8 GB RAM |
| Worker Pods | 1 CPU, 2 GB RAM each |
| Max Workers | 16 |
| Ray Image | `rayproject/ray:2.46.0` |
| Orchestration | KubeRay Helm chart |

Each worker runs as an isolated Kubernetes pod. Workers are distributed across physical nodes and communicate over the cluster network.

---

## Experiment

PPO on LunarLander-v3, 30 training iterations, 4000-timestep batches, CPU-only. We ran 5 configurations: 1, 2, 4, 8, and 16 workers.

---

## Training time

| Workers | Time (min) | Avg Iter (s) |
|---------|-----------|--------------|
| 1 | 13.89 | 27.8 |
| 2 | 11.75 | 23.5 |
| 4 | 10.77 | 21.5 |
| 8 | 10.36 | 20.7 |
| 16 | 10.37 | 20.7 |

![Training time vs workers](../assets/training-time-by-workers.png)

Wall-clock time decreases modestly from 1 to 4 workers (13.9 → 10.8 min) then plateaus. The cluster was under heavier load during this run, which inflated absolute times compared to earlier experiments. The trend shows that parallelism helps reduce iteration time, but gains flatten quickly because LunarLander episodes are cheap to simulate and the centralized gradient update becomes the bottleneck.

---

## Learning quality

![Reward curves](../assets/reward-curves.png)

| Workers | Best Reward | Final Reward | Avg Reward |
|---------|-------------|--------------|------------|
| 1 | +20.30 | +17.51 | -40.03 |
| 2 | +27.41 | +27.41 | -51.50 |
| 4 | +197.97 | +138.06 | +6.50 |
| 8 | +49.03 | +41.14 | -27.92 |
| 16 | +82.52 | +50.85 | -31.24 |

The 4-worker run achieved the highest reward (+197.97) and the only positive average (+6.50). The 16-worker run had the second-highest peak (+82.52). These were 30-iteration runs without a fixed seed, so they do not establish a reliable relationship between worker count and learning quality.

---

## Findings

- Training time fell from about 14 minutes with one worker to 10.4 minutes with 8 or 16 workers. Most of the gain arrived by four workers.
- Reward varied enough between runs that worker count alone does not explain learning quality.
- LunarLander is a light workload. A more expensive environment or larger batches would spend more time collecting experience and leave more work for additional workers.

---

## Next steps

- Increase batch size (16k-32k timesteps) so collection time dominates and workers have more to parallelize.
- Run multiple seeds per configuration to separate scaling effects from RL variance.
- Test a more compute-intensive environment where per-step simulation is expensive.
