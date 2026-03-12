# Distributed Scaling on NRP Nautilus

**Team**: Salif Sanogo, Thomas Hagos, Kyle Wong | **CSC 491** | March 2026

---

## Objective

Measure how scaling from 1 to 16 distributed workers affects PPO training speed and learning quality on LunarLander-v3.

---

## Cluster Setup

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

## Training Time

| Workers | Time (min) | Avg Iter (s) |
|---------|-----------|--------------|
| 1 | 4.17 | 8.3 |
| 2 | 4.35 | 8.7 |
| 4 | 4.36 | 8.7 |
| 8 | 4.18 | 8.4 |
| 16 | 4.50 | 9.0 |

![Training time vs workers](time_vs_workers.png)

Wall-clock time is flat across all worker counts. LunarLander episodes are cheap to simulate, so the centralized gradient update dominates each iteration. Coordination overhead offsets any parallel collection gains.

---

## Learning Quality

![Reward curves](reward_curves.png)

| Workers | Best Reward | Final Reward | Avg Reward |
|---------|-------------|--------------|------------|
| 1 | +43.84 | +42.89 | -24.96 |
| 2 | +66.34 | +48.59 | -20.70 |
| 4 | +10.09 | -117.79 | -54.32 |
| 8 | +56.46 | +28.06 | -42.13 |
| 16 | +113.97 | +56.08 | -12.17 |

The 16-worker run reached the highest reward (+113.97) and best average (-12.17). More workers collect more diverse experience, which helps the policy explore effectively. The 4-worker run performed worst due to RL stochasticity — variance across runs is high with only 30 iterations and a single seed.

---

## Findings

1. **No wall-clock speedup** for this workload. The environment is too lightweight and the batch too small for parallelism to outweigh coordination overhead.
2. **More workers improve exploration**. 16 workers achieved the best reward, suggesting diverse parallel experience helps convergence even when it doesn't save time.
3. **Scaling benefits depend on workload**. Heavier environments and larger batches would shift the bottleneck to experience collection, where more workers would provide clear speedups.

---

## Next Steps

- Increase batch size (16k-32k timesteps) so collection time dominates and workers have more to parallelize.
- Run multiple seeds per configuration to separate scaling effects from RL variance.
- Test a more compute-intensive environment where per-step simulation is expensive.
