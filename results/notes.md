# Experiment Results: Impact of Hardware and Parallelism on PPO Performance

## Overview

This experiment evaluates the effect of hardware scaling and parallel environment sampling on the performance of a PPO agent in the **LunarLander-v3** environment. We compare runs across different hardware setups and worker configurations to understand how compute resources influence reinforcement learning outcomes.

---

## Key Configurations

| Setup   | CPU Cores | RAM      | Workers | Final Reward | Best Reward |
| ------- | --------- | -------- | ------- | ------------ | ----------- |
| Laptop  | 16 cores  | 15.2 GB  | 4       | **115.05**   | **125.41**  |
| Cluster | 80 cores  | 376.5 GB | 4       | 40.06        | 54.18       |

---

## Observations

### 1. Hardware Scaling Alone Does Not Improve Performance

Despite significantly stronger hardware, the cluster setup underperformed compared to the laptop. While the cluster completed training faster, it produced a substantially weaker policy.

### 2. Parallelism Introduced Instability

Increasing the number of workers from 1 to 4 degraded learning performance on the cluster:

* Learning remained negative for longer
* Improvement was slower and less consistent
* Final reward plateaued at a much lower value

### 3. PPO Sensitivity to Batch Composition

With multiple workers, PPO collected larger batches per iteration. This resulted in:

* Noisier gradient updates
* Less on-policy data
* Reduced stability during training

### 4. Episode Length Differences

* Laptop runs reached **800–1000 step episodes**, indicating prolonged survival and higher reward strategies.
* Cluster runs plateaued around **400–450 steps**, suggesting less effective policies.

---

## Interpretation

The results suggest that:

> Increasing the number of workers without adjusting PPO hyperparameters leads to degraded learning performance due to larger, noisier, and less on-policy training batches.

This highlights a key limitation in distributed reinforcement learning:

* More compute improves **throughput**
* But does not inherently improve **learning quality**

---

## Implications

* Distributed RL systems require **careful tuning** when scaling.
* Key parameters affected by parallelism include:

  * Batch size
  * Rollout length
  * Learning rate
  * Number of SGD iterations

Without adjusting these, additional compute can harm performance rather than improve it.

---

## Conclusion

This experiment demonstrates that naïve scaling of compute resources in reinforcement learning can lead to worse outcomes. Effective distributed training requires coordination between data collection and optimization to maintain stable and efficient learning.

---
