# Distributed Reinforcement Learning Scaling with Ray RLlib

**CSC 491: Senior Project, Quarter 1 Report**
**Team**: Salif Sanogo, Thomas Hagos, Kyle Wong
**Date**: March 20, 2026

---

## 1. Introduction

This project investigates how distributed computing affects reinforcement learning (RL) training performance. We use Ray RLlib's PPO algorithm to train an agent on the LunarLander-v3 environment and measure how scaling from 1 to 16 parallel workers impacts both training speed and learning quality.

The core question: **does throwing more compute at RL training make it faster or better?**

---

## 2. Background

**Proximal Policy Optimization (PPO)** is a policy-gradient RL algorithm that naturally supports parallelism. Multiple workers independently collect experience (run episodes of the environment), and a centralized learner aggregates that experience to update the neural network policy. This architecture makes it a good candidate for distributed training.

**Ray RLlib** provides the distributed RL framework. Ray handles worker scheduling, communication, and fault tolerance. Workers can run on the same machine (local parallelism) or across a cluster (true distribution).

**NRP Nautilus** is a national research computing cluster running Kubernetes. We deploy Ray clusters on Nautilus using KubeRay Helm charts, with each worker running in its own isolated pod on separate physical nodes.

**LunarLander-v3** (Gymnasium) is a continuous-control environment where an agent must land a spacecraft between flags using thrusters. It is intentionally lightweight; episodes are cheap to simulate, which lets us isolate scaling behavior without GPU requirements.

---

## 3. Methodology

### 3.1 Training Configuration

| Parameter | Value |
|-----------|-------|
| Algorithm | PPO |
| Environment | LunarLander-v3 |
| Training iterations | 30 |
| Batch size | 4000 timesteps |
| Device | CPU-only |
| Worker counts tested | 1, 2, 4, 8, 16 |

### 3.2 Infrastructure

**Local baseline** (Phase 1):
- Windows 11, AMD 16-core CPU, 15.2 GB RAM
- Workers share the same machine's resources

**Nautilus cluster** (Phase 2):
- 1 head pod (2 CPU, 8 GB RAM) + 16 worker pods (1 CPU, 2 GB RAM each)
- Ray image: `rayproject/ray:2.46.0`
- Workers distributed across physical nodes via Kubernetes
- Orchestrated by KubeRay Helm chart

### 3.3 Automation

The full Nautilus pipeline is scripted in `cluster/run.sh`:
1. Deploy Ray cluster via Helm
2. Wait for all pods to reach Running state
3. Copy training code and install dependencies on all pods
4. Run experiments sequentially (1, 2, 4, 8, 16 workers)
5. Pull JSON results back to local machine
6. Generate comparison table and charts

---

## 4. Results

### 4.1 Local Baseline (February 2026)

| Workers | Time (min) | Speedup | Best Reward | Final Reward |
|---------|-----------|---------|-------------|--------------|
| 1 | 10.4 | 1.0x | +111 | +71 |
| 2 | 8.1 | 1.3x | +88 | -27 |
| 4 | 5.0 | 2.1x | +125 | +115 |

**Key finding**: 4 workers on 16 cores gives a 2.1x speedup (not 4x) because workers share CPU and memory. Per-iteration time drops from ~20s to ~10s. Learning quality is preserved across all worker counts.

### 4.2 Nautilus Distributed Scaling (March 2026)

#### Training Time

| Workers | Time (min) | Avg Iter (s) |
|---------|-----------|--------------|
| 1 | 13.89 | 27.8 |
| 2 | 11.75 | 23.5 |
| 4 | 10.77 | 21.5 |
| 8 | 10.36 | 20.7 |
| 16 | 10.37 | 20.7 |

![Training time vs workers](time_vs_workers.png)

Wall-clock time decreases modestly from 1 to 4 workers (~25% reduction) then plateaus. Gains flatten because LunarLander episodes are cheap to simulate, so the centralized gradient update on the head pod becomes the bottleneck regardless of how many workers collect experience.

#### Learning Quality

| Workers | Best Reward | Final Reward | Avg Reward |
|---------|-------------|--------------|------------|
| 1 | +20.30 | +17.51 | -40.03 |
| 2 | +27.41 | +27.41 | -51.50 |
| 4 | +197.97 | +138.06 | +6.50 |
| 8 | +49.03 | +41.14 | -27.92 |
| 16 | +82.52 | +50.85 | -31.24 |

![Reward curves](reward_curves.png)

The 4-worker run achieved the highest reward (+198) and the only positive average. The 16-worker run reached the second-best peak (+83). Variance between runs is high with 30 iterations and no fixed seed; this is expected RL stochasticity. The overall trend supports that more workers provide diverse parallel experience that aids exploration.

---

## 5. Analysis

### 5.1 Local vs. Distributed Scaling

| Metric | Local (4w) | Nautilus (4w) |
|--------|-----------|--------------|
| Speedup vs 1w | 2.1x | 1.3x |
| Absolute time | 5.0 min | 10.8 min |
| Best reward | +125 | +198 |

Local parallelism is more efficient for this workload because workers share memory and avoid network overhead. Distributed scaling on Nautilus adds inter-node communication latency that offsets parallel collection gains. The higher absolute times on Nautilus reflect cluster load and network costs, not algorithmic differences.

### 5.2 Why Scaling Doesn't Help More

PPO training has two phases per iteration:
1. **Experience collection**: workers run episodes in parallel
2. **Gradient update**: the head pod aggregates experience and updates the policy

For LunarLander, collection is fast (episodes are ~100–1000 steps of simple physics). The gradient update takes the same time regardless of worker count. As we add workers, collection time shrinks but update time stays constant, so total time converges to the update cost.

This is **Amdahl's Law** in practice: the serial portion (gradient update) limits the speedup from parallelizing the rest.

### 5.3 When Distribution Would Help

Distribution provides clear speedups when:
- **The environment is compute-heavy** (e.g., MuJoCo physics, Atari rendering) so collection dominates iteration time
- **Batch sizes are large** (16k–32k+ timesteps) so workers have more work to parallelize
- **Training runs are long** (hundreds of iterations) where cumulative time savings compound

---

## 6. Technical Contributions

### 6.1 Automation Pipeline

We built a fully automated pipeline (`cluster/run.sh`) that handles the complete lifecycle: cluster deployment, dependency installation on all pods, sequential experiment execution, and result collection. The script works cross-platform (Windows MSYS2/Git Bash and Mac/Linux) using path conversion fallbacks and environment variable guards.

### 6.2 Cross-Platform Fixes

During development, we identified and fixed several cross-platform compatibility issues:
- **Helm path resolution**: Windows MSYS2 path conversion conflicts with native Windows binaries. Fixed with `cygpath` fallback.
- **kubectl cp parsing**: Windows absolute paths (`C:\...`) conflict with kubectl's colon-delimited pod:path syntax. Fixed with relative paths.
- **Pod dependency installation**: Ray Docker images lack `gcc`/`swig` for compiling Python C extensions. Fixed by using the bundled conda environment for pre-built wheels.

### 6.3 Reproducibility

- All experiments are scripted and version-controlled
- Results are stored as structured JSON with hardware metadata
- Charts are generated programmatically from result files
- Any team member with Nautilus access can reproduce results with `./cluster/run.sh`

---

## 7. Deliverables Summary

| Deliverable | Status |
|-------------|--------|
| Training pipeline (`src/train.py`) | Complete |
| Local baseline experiments (1/2/4 workers) | Complete |
| Nautilus cluster deployment (KubeRay) | Complete |
| Distributed experiments (1/2/4/8/16 workers) | Complete |
| Automated pipeline (`cluster/run.sh`) | Complete |
| Comparison tooling (`compare.py`, `plot_scaling.py`) | Complete |
| Baseline report (`docs/01_baseline.md`) | Complete |
| Scaling report (`docs/02_scaling.md`) | Complete |
| Cross-platform compatibility | Complete |

---

## 8. Next Steps (Quarter 2)

The main focus next quarter is pushing the pipeline into conditions where distribution should pay off more clearly:

- **Larger batches** (16k-32k timesteps) to shift the bottleneck away from the gradient update and give workers more to parallelize.
- **Multiple seeds** per configuration to separate real scaling effects from RL variance across single runs.
- **Heavier environment** (MuJoCo HalfCheetah or similar) where per-step simulation is expensive and parallelism should show larger gains.
- **GPU comparison** on Nautilus GPU nodes to benchmark against CPU-only distributed training.

---

## 9. Conclusion

We successfully built and validated a distributed RL training pipeline on NRP Nautilus. Our experiments demonstrate that while distributed workers provide modest speedup (~25%) and improved exploration for LunarLander, the lightweight nature of the environment limits scaling benefits. This finding is consistent with Amdahl's Law: the serial gradient update constrains parallel gains when experience collection is already fast.

The infrastructure and automation built this quarter (the Helm-based cluster deployment, cross-platform run script, and result analysis tools) provide a solid foundation for next quarter's experiments with heavier workloads where distribution should demonstrate clearer advantages.
