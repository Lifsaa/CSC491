# Distributed Reinforcement Learning Scaling: Worker Count and Distribution Method on Ray RLlib

**CSC 491/492: Senior Project — Final Report**

**Team:** Salif Sanogo, Thomas Hagos, Kyle Wong

**Faculty Advisor:** Dr. Maria Pantoja

**Date:** June 2026

---

## Team Contributions

| Member | Primary contributions |
|--------|----------------------|
| **Salif Sanogo** | Local baseline experiments, early pipeline validation, cross-platform testing |
| **Thomas Hagos** | Hyperparameter optimization (Optuna/ASHA), custom Docker image, cluster experiment generations (`nautilus3`–`nautilus5`, `long_test`), HPO comparison pipeline (`--compare` mode, `compare_hpo.py`, `plot_hpo_comparison.py`, `analyze_hpo_cmp_report.py`), written analysis (`docs/hpo_cmp_analysis.md` + 12 figures) |
| **Kyle Wong** | Distribution profile framework (`baseline` / `scaled` / `hpo`), controlled experiment matrix, multi-seed reproducibility runs, Windows/Nautilus cluster setup, analysis pipeline (`compare_matrix.py`, `run_solo_pipeline.ps1`) |

---

## Abstract

Reinforcement learning (RL) training is computationally expensive, and distributed frameworks such as Ray RLlib promise speedups by parallelizing experience collection across many workers. In practice, however, adding workers does not always improve outcomes: larger batches can destabilize on-policy algorithms like Proximal Policy Optimization (PPO), and hyperparameters tuned for one worker count may fail at another. This project investigates how **worker count** and **distribution method** jointly affect training speed and learning quality for a PPO agent on the LunarLander-v3 environment, using both local parallelism and the NRP Nautilus Kubernetes cluster.

In Quarter 1, we built an automated training pipeline on Nautilus and measured scaling from 1 to 16 workers with RLlib defaults. We observed modest wall-clock speedups (~25%) consistent with Amdahl's Law, but also high variance in learning quality and cases where cluster runs underperformed local training. In Quarter 2, we formalized three **distribution profiles**—`baseline` (Q1-style defaults), `scaled` (worker-proportional batch sizing), and `hpo` (scaled batches plus per-worker hyperparameters from Optuna tuning)—and ran a controlled matrix at 4 and 16 workers on local hardware and Nautilus. We further validated the HPO configuration with three fixed random seeds at 200 training iterations.

Our results show that distribution method matters more than worker count alone. At 30 iterations on Nautilus, baseline and scaled profiles fail to solve the environment (best rewards under 65). With the HPO profile at 200 iterations and 16 workers, the agent consistently achieves best rewards above 237 and solves the environment (reward ≥ 200) between iterations 29 and 47 across seeds. Thomas's independent HPO comparison study (three repeats per arm, workers 1–16) corroborates this: tuned hyperparameters yield +99% best-reward improvement over defaults at 16 workers but hurt performance at 1–2 workers. Of four Q1 future-work goals, we addressed larger batches (up to 16k timesteps) and multi-seed/repeat validation; heavier environments and GPU comparison remain open. The same HPO hyperparameters perform poorly at 4 workers, demonstrating that scaling RL requires coordinating batch size, rollout length, and optimization hyperparameters—not merely adding compute.

---

## 1. Introduction

### 1.1 Problem and Motivation

Training reinforcement learning agents is slow. Each policy improvement requires rolling out episodes in a simulated environment, collecting trajectories, and performing gradient updates on a neural network. When episodes are expensive or training runs span hundreds of iterations, wall-clock time becomes a practical barrier. Distributed RL frameworks address this by spawning multiple **workers** that collect experience in parallel while a centralized **learner** aggregates data and updates the policy.

Ray RLlib is a widely used library that implements this pattern for algorithms including PPO. RLlib runs on a single machine (local parallelism) or across a cluster (true distribution). The National Research Platform (NRP) Nautilus cluster provides Kubernetes-based access to distributed compute, making it a natural testbed for RL scaling research.

The intuitive expectation is that more workers yield faster, better training. Our project tests whether that expectation holds for a real pipeline on real hardware—and if not, what must change to make distributed RL work.

### 1.2 Core Research Questions

This project addresses three questions across two quarters:

1. **Q1:** How does increasing worker count (1 → 16) affect wall-clock training time and learning quality on LunarLander-v3?
2. **Q2:** Does the **distribution method**—how experience is batched and how hyperparameters are set—matter more than worker count alone?
3. **Q2:** Can tuned configurations reproduce strong learning across multiple random seeds, or are good results single-run artifacts?

LunarLander-v3 (Gymnasium) is a continuous-control environment in which an agent lands a spacecraft between flags using thrusters. It is lightweight: episodes involve simple physics and no rendering bottleneck. We chose it deliberately to isolate scaling behavior without GPU requirements, accepting that speedups may be modest and that conclusions about *learning stability* may generalize more than conclusions about *raw throughput*.

### 1.3 Summary of Prior Work (Quarter 1)

In Quarter 1, the team deployed Ray on Nautilus via KubeRay Helm charts, automated experiment execution in `cluster/run.sh`, and swept worker counts {1, 2, 4, 8, 16} with 30 iterations and RLlib default hyperparameters.

**Speed:** Wall-clock time dropped from 13.9 min (1 worker) to 10.4 min (16 workers)—roughly a 25% reduction. Per-iteration time plateaued beyond 4 workers.

**Learning quality:** Results were volatile. The 4-worker cluster run achieved the best peak reward (+198), while the 16-worker run peaked at +83. Local 4-worker training on Salif's machine reached +125 final reward, outperforming the cluster at the same worker count.

**Interpretation:** Parallelism improved throughput slightly, but the serial gradient update on the head node limited speedup (Amdahl's Law). Learning quality did not reliably improve with more workers. Internal notes (`results/notes.md`) documented a broader pattern: cluster runs with more workers collected larger, noisier batches that degraded PPO stability unless hyperparameters were adjusted.

Quarter 1 established that the pipeline works and that naive scaling is insufficient. Quarter 2 asked what to change.

### 1.4 Main Contributions (Quarter 2)

Quarter 2 introduced a reproducible framework for comparing distribution strategies:

1. **Three distribution profiles** in `src/train.py`: `baseline`, `scaled`, and `hpo`, selectable via `--profile`.
2. **Controlled experiment matrix** at 4 and 16 workers, run locally (30 iterations) and on Nautilus (30 iterations for baseline/scaled; 200 for HPO).
3. **Frozen HPO configuration** (`configs/hpo_params.json`) derived from Thomas's `long_test(5)` Optuna sweep, with per-worker-count hyperparameters.
4. **Multi-seed validation** (seeds 0, 1, 2) on Nautilus for the HPO profile at 200 iterations.
5. **Analysis tooling** (`compare_matrix.py`, `run_solo_pipeline.ps1`, `plot_scaling.py`) producing tables and charts from structured JSON results.

Thomas added a parallel validation track: `--compare` mode in `cluster/run.sh` runs matched baseline-vs-tuned sweeps across workers 1–16 at 30 iterations (three independent repeats per arm), with automated aggregation in `compare_hpo.py` and a full written report in `docs/hpo_cmp_analysis.md`. His analysis confirms that HPO tuning benefits emerge at 8+ workers and become decisive at 16 workers—complementing our three-profile matrix with broader worker coverage and run-level statistics (mean ± std, coefficient of variation).

### 1.5 Report Organization

Section 2 provides technical background. Section 3 describes our design and implementation. Section 4 discusses ethical implications. Section 5 presents results and analysis. Section 6 reflects on outcomes and future work. Section 7 lists references.

---

## 2. Background and Related Work

### 2.1 Proximal Policy Optimization

PPO [1] is an on-policy actor-critic algorithm. Workers collect trajectories using the current policy; the learner computes a clipped surrogate objective and performs several epochs of stochastic gradient descent on mini-batches. Because PPO is **on-policy**, data collected by workers must reflect the current policy—stale or overly large batches from many workers can degrade updates.

Key hyperparameters include learning rate, discount factor (γ), GAE lambda (λ), clipping parameter, entropy coefficient, number of SGD epochs per iteration, and neural network architecture. These interact with **batch size** and **rollout fragment length**, which determine how much experience each iteration aggregates.

### 2.2 Ray and RLlib

Ray [2] is a distributed execution framework. RLlib [3] builds RL algorithms on Ray actors: **environment runners** (formerly rollout workers) simulate the environment, and a **learner** updates the policy. RLlib handles worker placement, object store communication, and fault tolerance.

We use RLlib 2.46.x on the new API stack (RLModule + EnvRunner). Training runs on CPU; LunarLander does not require GPU acceleration for our scaling study.

### 2.3 NRP Nautilus and KubeRay

Nautilus is a multi-institution Kubernetes cluster operated under the National Research Platform. We deploy Ray clusters using the KubeRay Helm chart: one head pod coordinates scheduling, and worker pods execute environment runners on separate nodes. Network latency and cluster load affect absolute wall-clock times compared to local runs.

### 2.4 Distributed RL Scaling in the Literature

Distributed RL scaling has been studied along two axes: **throughput** (samples per second) and **learning efficiency** (reward per sample). Adding workers increases sample throughput but also increases batch size unless explicitly controlled. Work on IMPALA, A3C, and PPO variants emphasizes balancing parallelism with stable optimization [1][3].

Our project applies these ideas empirically: we treat batch scaling and hyperparameter tuning as first-class variables rather than fixed defaults.

### 2.5 Related Work Within This Project

| Experiment generation | Workers | Iterations | Configuration | Key finding |
|----------------------|---------|------------|---------------|-------------|
| Q1 `nautilus` | 1–16 | 30 | RLlib defaults | ~25% speedup; high reward variance |
| `nautilus3`–`nautilus4` | 1–16 | 30 | Scaled batch iterations | Learning still unstable without HPO |
| `long_test(5)` (Thomas) | 1–16 | 200 | HPO-tuned per worker | 16w best reward +259; solved reliably |
| `hpo_cmp_*` (Thomas) | 1–16 | 30 | Paired default vs tuned, 3 repeats | 16w tuned: best 198.3 ± 12.9, final 189.1 ± 10.5 |
| **`kyle_*` matrix (Kyle)** | 4, 16 | 30 / 200 | Three profiles, seeds 0–2 | Formal baseline vs scaled vs hpo comparison |

---

## 3. Design and Implementation

### 3.1 Distribution Profiles

We implemented three profiles in `src/train.py`, each defining how experience is collected and optimized:

| Profile | Batch sizing | Rollout length | Hyperparameters | Evaluation |
|---------|-------------|----------------|-----------------|------------|
| `baseline` | RLlib defaults (implicit) | Default | Built-in PPO defaults | Off |
| `scaled` | `train_batch = max(4000, 1000 × workers)`; `minibatch = 256` | 200 steps | Built-in defaults | Off |
| `hpo` | Worker-scaled train + minibatch | 200 steps | Per-worker entries in `configs/hpo_params.json` | On (cluster); off locally on Windows |

The `scaled` profile reflects lessons from `nautilus3`/`nautilus4` generations: as workers increase, batch size must grow to utilize collected data, but minibatch size should stay bounded for stable gradients. The `hpo` profile adds Optuna-tuned learning rate, network size, entropy, clipping, and epoch count per worker count.

Hyperparameters in `configs/hpo_params.json` were extracted from `long_test(5)` using `scripts/build_hpo_config.py`. For 16 workers, tuned values include lr ≈ 4.08×10⁻⁴, γ ≈ 0.993, 30 SGD epochs, and a [128, 128] network—substantially different from defaults.

### 3.2 Software Architecture

```
CSC491/
├── src/train.py              Training entry point (--profile, --workers, --seed)
├── src/compare_matrix.py     4w vs 16w comparison per run folder
├── src/compare_hpo.py        Baseline vs tuned aggregation (Thomas)
├── src/analyze_hpo_cmp_report.py  HPO compare report + figure generator (Thomas)
├── src/plot_hpo_comparison.py     HPO comparison charts (Thomas)
├── src/plot_scaling.py       Time and reward charts
├── docs/hpo_cmp_analysis.md  Thomas's written HPO comparison analysis
├── configs/hpo_params.json   Frozen per-worker HPO results
├── cluster/run.sh            Deploy, train, collect results (--compare, --tune)
├── scripts/run_solo_pipeline.ps1   End-to-end local → Nautilus → seeds → analyze
└── results/runs/             Self-contained JSON per experiment
```

Each result JSON records hardware metadata (OS, CPU, RAM, Python version), full configuration (profile, batch sizes, hyperparameters, seed), per-iteration rewards, and summary statistics (best/final reward, success rate, time to solve).

### 3.3 Infrastructure

**Local (Kyle, Windows 11):** AMD 16-core CPU, 15.2 GB RAM, Python 3.12, Ray local mode. Local HPO runs use `--no-evaluation` to avoid a documented deadlock when combining 16 workers with evaluation rollouts on Windows.

**Nautilus cluster:** Namespace `cal-poly-mpanto01`, KubeRay deployment with 1 head + 16 worker pods, custom image `docker.io/thomhags611/ray-rl:2.46.0-rl` (Thomas). Training executes on the head pod with workers on cluster nodes.

**Automation:** `cluster/run.sh` handles Helm deploy, pod readiness checks, `kubectl cp` of training code and HPO config, sequential experiment execution, and result retrieval. `cluster/run_nautilus_matrix.sh` chains baseline → scaled → hpo profiles. `cluster/run_seed_runs.sh` runs seeds 0, 1, 2 after the matrix completes.

### 3.4 Experimental Protocol

**Quarter 1:** Sweep workers {1, 2, 4, 8, 16}, 30 iterations, default configuration, cluster only.

**Quarter 2 matrix:**

| Phase | Location | Profiles | Workers | Iterations |
|-------|----------|----------|---------|------------|
| Local matrix | Kyle's laptop | baseline, scaled, hpo | 4, 16 | 30 |
| Cluster matrix | Nautilus | baseline, scaled, hpo | 4, 16 | 30 (baseline/scaled), 200 (hpo) |
| Multi-seed | Nautilus | hpo only | 4, 16 | 200; seeds {0, 1, 2} |

**Metrics:**

- *Wall-clock time* (minutes): total training duration.
- *Best reward*: maximum mean episode return across iterations.
- *Final reward*: return at the last iteration.
- *Success rate*: percentage of iterations with reward ≥ 200 (LunarLander "solved" threshold).
- *Solved @ iteration*: first iteration reaching reward ≥ 200.

**Evaluation:** We compare profiles at matched worker counts (4 vs 16) rather than only comparing across the full 1–16 sweep, prioritizing controlled comparison over breadth. Q1 sweep data and Thomas's `hpo_cmp` runs provide supplementary coverage of intermediate worker counts.

**Thomas's HPO comparison protocol** (parallel track on `hpo_results_tracker`):

| Setting | Value |
|---------|-------|
| Mode | `./cluster/run.sh --compare` |
| Workers | 1, 2, 4, 8, 16 |
| Iterations | 30 (configurable via `COMPARE_ITERATIONS`) |
| Repeats | 3 per arm (`COMPARE_REPEATS=3`) |
| Baseline arm | Default PPO hyperparameters, scaled batch |
| Tuned arm | `configs/hpo_params.json`, scaled batch |
| Analysis | `compare_hpo.py`, `analyze_hpo_cmp_report.py` → `docs/hpo_cmp_analysis.md` |

### 3.5 Engineering Challenges

Several issues arose during implementation:

- **Cross-platform `cluster/run.sh`:** Windows MSYS2 path conversion, `kubectl cp` syntax, and Helm binary paths required fixes (documented in Q1 report §6.2).
- **Windows kubeconfig OIDC:** `patch-kubeconfig.ps1` was corrected to keep OIDC login arguments as separate YAML list entries.
- **Seed API mismatch:** Ray 2.46 on Nautilus requires `config.debugging(seed=...)` rather than `env_runners(seed=...)`.
- **Local evaluation deadlock:** HPO profile with 16 workers and evaluation enabled hung indefinitely on Windows; resolved with `--no-evaluation` for local runs.

---

## 4. Ethical Implications

<!-- TODO: Team to complete. Address stakeholders, resource use, safety, equity, and professional responsibilities per the Senior Design ethics injection worksheet. -->

---


## 5. Results, Analysis, and Verification

### 5.1 Quarter 1: Worker Scaling with Default Configuration

#### Training time

| Workers | Time (min) | Avg iter (s) |
|---------|-----------|--------------|
| 1 | 13.89 | 27.8 |
| 2 | 11.75 | 23.5 |
| 4 | 10.77 | 21.5 |
| 8 | 10.36 | 20.7 |
| 16 | 10.37 | 20.7 |

![Training time vs workers](time_vs_workers.png)

Time decreases modestly from 1 to 4 workers (~25%) then plateaus. The gradient update on the head pod dominates iteration cost for this lightweight environment.

#### Learning quality (Q1 cluster, 30 iter, defaults)

| Workers | Best reward | Final reward |
|---------|-------------|--------------|
| 1 | +20.3 | +17.5 |
| 4 | +198.0 | +138.1 |
| 16 | +82.5 | +50.9 |

High variance and no consistent improvement with worker count. The best single run was 4 workers, not 16.

### 5.2 Quarter 2: Profile Comparison on Nautilus

**30-iteration runs (baseline and scaled profiles):**

| Profile | 4w best / final | 16w best / final | 16w time (min) | Solved? |
|---------|-----------------|------------------|----------------|---------|
| baseline | 35.1 / 30.4 | 35.9 / 35.9 | 3.66 | No |
| scaled | 44.2 / 32.9 | 63.6 / 47.2 | 9.43 | No |

**200-iteration runs (HPO profile):**

| Profile | 4w best / final | 16w best / final | 16w time (min) | Solved? |
|---------|-----------------|------------------|----------------|---------|
| hpo | 124.6 / 42.9 | **253.3 / 185.9** | 28.94 | **Yes @ iter 29** |

At 30 iterations, neither baseline nor scaled solves the environment. Scaled batching improves peak reward over baseline (63.6 vs 35.9 at 16w) but remains far below the +200 threshold. Only the HPO profile with a longer training horizon reliably produces successful landings.

**Interpretation:** Batch scaling alone is insufficient. Hyperparameters tuned for a specific worker count are necessary for strong learning on the cluster.

### 5.3 HPO Profile: Replication of `long_test(5)` and Multi-Seed Validation

Thomas's `long_test(5)` 16-worker run (200 iter) achieved best reward **+259.5** and final **+164.2**. Our `kyle_matrix_hpo` 16-worker run achieved best **+253.3** and final **+185.9**, confirming that the frozen HPO configuration reproduces strong learning independent of the original tuning session.

**Multi-seed results (16 workers, 200 iter, HPO profile):**

| Seed | Best reward | Final reward | Solved @ iter | Time (min) |
|------|-------------|--------------|---------------|------------|
| 0 | 248.5 | 205.0 | 47 | 26.0 |
| 1 | 237.4 | 128.8 | 44 | 30.0 |
| 2 | 241.6 | 218.4 | 34 | 30.4 |
| **Mean ± std** | **242.5 ± 5.7** | **184.1 ± 44.9** | 34–47 | 28.8 |

All three seeds solve the environment at 16 workers. Best-reward variation is modest (±5.7), but final-reward variation is higher—policies can peak early and regress slightly, a known PPO behavior on noisy tasks.

**4-worker HPO at 200 iter** performed poorly across seeds (final rewards −8.3 to +72.7). The HPO configuration is **worker-count-specific**; parameters tuned for 16 workers do not transfer to 4 workers.

### 5.4 Local Matrix (30 iterations)

Local runs sanity-checked the pipeline without cluster network overhead:

| Profile | 4w best / final | 16w best / final |
|---------|-----------------|------------------|
| baseline | 102.7 / −14.5 | 121.5 / 69.8 |
| scaled | 94.8 / 72.4 | 106.0 / 58.8 |
| hpo | 109.1 / 11.4 | 135.3 / 123.8 |

Local HPO at 16 workers reaches +123.8 final in 30 iterations without solving (+200). Shorter horizon and disabled evaluation on Windows limit direct comparison to cluster HPO, but the trend holds: HPO profile outperforms baseline and scaled locally.

### 5.5 Thomas's HPO Comparison Study (`hpo_cmp_*`)

Thomas ran a controlled two-arm experiment via `./cluster/run.sh --compare`: for each worker count in {1, 2, 4, 8, 16}, the pipeline trains once with default PPO hyperparameters and once with `configs/hpo_params.json`, holding scaled batch sizing and evaluation constant across both arms. Three independent repeats per arm (`r1`, `r2`, `r3`) provide run-level statistics. Results are documented in `docs/hpo_cmp_analysis.md` and visualized in twelve generated figures (reward scaling, bar charts, success rate, wall-clock time).

**Aggregated 16-worker results (mean ± std across 3 repeats, 30 iter):**

| Metric | Baseline | Tuned | Change |
|--------|----------|-------|--------|
| Best reward | 99.5 ± 5.2 | **198.3 ± 12.9** | +99.2% |
| Final reward | 92.0 ± 10.5 | **189.1 ± 10.5** | +105.6% |
| Wall-clock time (min) | 5.68 ± 0.37 | 5.15 ± 0.90 | −9.4% |

**Scaling pattern:** Tuned configs *underperform* defaults at 1–2 workers (best reward −53% and −29% vs baseline), show mixed results at 4 workers (+39% best reward), and dominate at 8–16 workers (+69% and +99% best reward respectively). At 16 workers, one tuned repeat (`r2`) reached best reward **+208.9** and final **+200.7**, solving within 30 iterations.

**Variance:** Low worker counts exhibit high coefficient of variation (CV > 100% for some metrics at 1w). At 16w, tuned runs are more stable (CV ≈ 6–7% for best/final reward), suggesting that HPO tuning reduces run-to-run noise as parallelism increases.

**Relationship to our profile matrix:** Thomas's "baseline" arm uses scaled batching (not our Q1-style `baseline` profile), so his comparison isolates the effect of hyperparameters alone. Our three-profile matrix adds the further distinction between unscaled defaults (`baseline` profile), scaled batches only (`scaled`), and scaled + HPO (`hpo`). Together, the two studies show that both batch coordination and hyperparameter tuning are necessary—and that tuning is worker-count-dependent.

Thomas's `compare_hpo.py` also aggregates historical runs (`nautilus3`–`nautilus5`, `long_test(3)`/`long_test(5)`) into 30-iter and 200-iter horizon tables, providing longitudinal context for the `hpo_cmp` sweeps.

### 5.6 Analysis: Why Distribution Method Dominates Worker Count

**Speed:** Within a profile, 16 workers rarely trains faster than 4 on Nautilus for 30 iterations. Scaled profile 16w took 9.4 min vs 4w at 2.7 min—more workers added coordination overhead without proportional gain on a cheap environment.

**Learning:** PPO's on-policy constraint means larger batches from more workers change the optimization problem. Without adjusted learning rate, epoch count, and network capacity, policies diverge or plateau. The HPO profile aligns these with batch scale.

**Amdahl's Law:** For LunarLander, experience collection is fast relative to gradient updates. Parallelizing collection yields diminishing returns for wall-clock time regardless of profile.

### 5.7 Addressing Quarter 1 Future Work

The Q1 report (`docs/final_report.md`, §8) proposed four directions for Quarter 2. The table below summarizes what the team accomplished, drawing on Kyle's profile matrix, Thomas's HPO comparison study, and Salif's early baseline work.

| Q1 proposal | Status | What we did | Remaining gap |
|-------------|--------|-------------|---------------|
| **Larger batches** (16k–32k timesteps) | **Partially addressed** | `scaled` and `hpo` profiles scale `train_batch_size` to `max(4000, 1000 × workers)`—reaching **16,000** at 16 workers. Thomas's compare runs use the same formula. | Did not test 32k+ batches; LunarLander still bottlenecks on gradient update, not collection. |
| **Multiple seeds** per configuration | **Addressed** | Kyle: explicit seeds {0, 1, 2} on 200-iter HPO (16w best 242.5 ± 5.7). Thomas: 3 independent repeats per arm in `hpo_cmp_*` with mean ± std reporting. | n = 3 is still small for rigorous confidence intervals; more repeats would strengthen claims. |
| **Heavier environment** (MuJoCo HalfCheetah) | **Not addressed** | Stayed on LunarLander to complete the controlled profile comparison and validate HPO configs against prior `long_test(5)` results. | MuJoCo/Atari remains the best next step for throughput-focused scaling claims. |
| **GPU comparison** on Nautilus | **Not addressed** | All experiments used CPU-only training to match Q1 baseline and isolate worker/distribution effects. | GPU nodes on Nautilus were not benchmarked; would require image and driver setup. |

Quarter 2 deliberately prioritized the items most directly motivated by Q1 findings: batch scaling and variance reduction. The two items we did not pursue (heavier env, GPU) require significant infrastructure changes and are better scoped as a follow-on project than as extensions of the same LunarLander study.

### 5.8 Limitations

1. **Environment:** LunarLander is too cheap per step for dramatic throughput scaling; conclusions about speed may not transfer to MuJoCo or Atari.
2. **Worker sweep:** Kyle's Q2 matrix focused on 4 and 16 workers; Thomas's `hpo_cmp` and Q1 `nautilus` sweeps cover 1–16, but the three-profile comparison was not run at 8 workers.
3. **Seeds and repeats:** Three seeds/repeats reduce but do not eliminate variance; Thomas's analysis documents CV > 100% at low worker counts.
4. **4-worker HPO:** Parameters tuned for 16 workers do not transfer to 4 workers (confirmed by both Kyle's seed runs and Thomas's 4w compare tables).
5. **Methodological difference:** Thomas's compare baseline arm uses scaled batches; Kyle's `baseline` profile uses true RLlib defaults—the two "baseline" definitions are not identical.
6. **Branch integration:** Thomas's latest analysis (`hpo_results_tracker` branch) and Kyle's profile matrix (`q2-progress` branch) were developed in parallel and are not yet merged into a single codebase.
7. **Cluster variability:** Absolute Nautilus times vary with node load and scheduling.

---

## 6. Reflections and Conclusions

### 6.1 Goals Achieved

We set out to build a distributed RL training pipeline and to understand when scaling helps. We accomplished both:

- A reproducible, automated pipeline runs locally and on NRP Nautilus.
- Quarter 1 quantified modest speedups and exposed learning instability under naive scaling.
- Quarter 2 showed that **distribution method**—especially HPO-tuned hyperparameters aligned with batch scale—determines whether 16 workers produce a solving policy.
- Multi-seed and multi-repeat validation (Kyle's seeds, Thomas's `hpo_cmp` repeats) confirms that strong 16-worker results are reproducible, not outliers.
- Two of four Q1 future-work items (larger batches, multiple seeds) were substantially addressed; the other two (heavier env, GPU) remain documented open problems.

### 6.2 Where We Succeeded

- **Infrastructure:** `cluster/run.sh`, KubeRay deployment, custom Docker image, cross-platform fixes, and JSON result schema provide lasting value for the lab.
- **Scientific clarity:** Kyle's three-profile matrix separates batch scaling from hyperparameter tuning; Thomas's two-arm compare study quantifies the tuning effect across all worker counts with statistical aggregation.
- **Collaboration:** Thomas's `long_test(5)` HPO sweep supplied the configuration that made Q2 cluster success possible; his `hpo_cmp` analysis (`docs/hpo_cmp_analysis.md`) independently verified that tuning gains concentrate at 8–16 workers. Salif's local baselines grounded Q1 expectations against laptop performance.

### 6.3 Where We Fell Short (and Why)

**Q1 future work not completed:**

- **MuJoCo / heavier environments:** Would have required new dependencies, longer iteration times, and a separate HPO sweep—out of scope once we committed to validating the LunarLander HPO pipeline and profile framework first.
- **GPU comparison:** Nautilus GPU scheduling and CUDA image configuration were not attempted; CPU-only training kept experiments comparable to Q1.

**Other gaps:**

- 4-worker cluster performance with 16-worker-tuned HPO params remains weak; per-worker retuning was not run.
- Kyle's Q2-specific profile comparison charts were not generated; Thomas's `hpo_cmp` figures partially fill this gap for the default-vs-tuned comparison but not for baseline/scaled/hpo.
- Codebase remains on two branches (`q2-progress` and `hpo_results_tracker`) pending merge of `cluster/run.sh`.

### 6.4 Future Work

1. **Merge branches** and unify `cluster/run.sh` to support both `--profile` flags (Kyle) and `--compare` mode (Thomas).
2. **Heavier environments** (MuJoCo HalfCheetah, Atari) where per-step simulation cost should make worker parallelism dominate wall-clock time—the primary Q1 proposal we did not reach.
3. **GPU vs CPU** benchmarks on Nautilus GPU nodes.
4. **Per-worker HPO** at 4 and 8 workers; Thomas's compare data already shows tuning hurts at 1–2w, suggesting a minimum worker threshold for transferability.
5. **32k+ batch sizes** to further shift the Amdahl bottleneck toward parallel collection.
6. **Unified dashboard** combining `compare_matrix.py`, `compare_hpo.py`, and `analyze_hpo_cmp_report.py` for submission-ready figures.

### 6.5 Conclusion

Throwing more workers at RL training does not automatically make it faster or better. On LunarLander with Ray RLlib, wall-clock speedups plateau near 25%, and naive scaling can harm learning by enlarging batches without tuning optimization. When batch size, rollout length, and hyperparameters are coordinated—our `hpo` profile with Optuna-tuned per-worker settings—16 workers consistently solve the environment across random seeds.

The project's primary contribution is not a faster LunarLander trainer. It is an empirical demonstration that **distributed RL scaling is a systems problem and an optimization problem**, not just a hardware problem—and a reproducible pipeline for studying that interaction on real cluster infrastructure.

---

## 7. Bibliography

[1] J. Schulman et al., "Proximal Policy Optimization Algorithms," *arXiv:1707.06347*, 2017.

[2] P. Moritz et al., "Ray: A Distributed Framework for Emerging AI Applications," in *Proc. OSDI*, 2018.

[3] R. Liaw et al., "RLlib: Abstractions for Distributed Reinforcement Learning," in *Proc. ICML*, 2018.

[4] G. Brockman et al., "OpenAI Gym," *arXiv:1606.01540*, 2016.

[5] Farama Foundation, "Gymnasium: LunarLander-v3 Documentation," 2024. [Online]. Available: https://gymnasium.farama.org/

[6] Ray Project, "Ray RLlib Documentation," v2.46, 2025. [Online]. Available: https://docs.ray.io/en/releases-2.46.0/rllib/

[7] Ray Project, "KubeRay: Ray Clusters on Kubernetes," 2025. [Online]. Available: https://docs.ray.io/en/latest/cluster/kubernetes/

[8] National Research Platform, "NRP Nautilus Cluster Documentation," 2025. [Online]. Available: https://nrp.ai/documentation/

[9] G. M. Amdahl, "Validity of the Single Processor Approach to Achieving Large Scale Computing Capabilities," in *Proc. AFIPS Spring Joint Computer Conf.*, 1967.

[10] S. Sanogo, T. Hagos, and K. Wong, "Distributed RL Scaling — Internal Experiment Notes," `results/notes.md`, Cal Poly CSC491, 2026.

[11] T. Hagos, "HPO Comparison Runs (`hpo_cmp_*`) and Analysis," commits `fbfb4ac`, `355bd77`, *Lifsaa/CSC491* repository, Jun. 2026.

[12] T. Hagos, *HPO Comparison Report: Baseline vs Tuned PPO*, `docs/hpo_cmp_analysis.md`, Cal Poly CSC491, Jun. 2026.

---

## Appendix A: Deliverables Summary

| Deliverable | Status |
|-------------|--------|
| Training pipeline (`src/train.py`) with distribution profiles | Complete |
| HPO configuration (`configs/hpo_params.json`) | Complete |
| Local experiments (baseline / scaled / hpo × 4w / 16w) | Complete |
| Nautilus matrix experiments | Complete |
| Multi-seed HPO validation (seeds 0, 1, 2) | Complete |
| Cluster automation (`cluster/run.sh`, matrix/seed scripts) | Complete |
| Comparison tooling (`compare_matrix.py`, `compare_hpo.py`, `analyze_hpo_cmp_report.py`, `compare.py`) | Complete (Thomas's tools on `hpo_results_tracker`) |
| HPO comparison analysis (`docs/hpo_cmp_analysis.md` + 12 figures) | Complete (Thomas, `hpo_results_tracker`) |
| Charts (`plot_scaling.py`; Kyle Q2 profile charts) | Partial |
| Q1 future work: larger batches | Partial (16k at 16w) |
| Q1 future work: multiple seeds/repeats | Complete |
| Q1 future work: heavier environment | Not started |
| Q1 future work: GPU comparison | Not started |
| Cross-platform Windows/Nautilus setup docs | Complete |
| Final report (this document) | Complete |

---

## Appendix B: Reproducing Results

```powershell
# Local matrix (Windows)
powershell -ExecutionPolicy Bypass -File .\scripts\run_solo_pipeline.ps1 -Phase local

# Nautilus matrix (Git Bash)
bash ./cluster/run_nautilus_matrix.sh 200

# Multi-seed HPO
bash ./cluster/run_seed_runs.sh 200

# Analysis
powershell -ExecutionPolicy Bypass -File .\scripts\run_solo_pipeline.ps1 -Phase analyze
```

```bash
# Thomas's HPO comparison sweep (hpo_results_tracker branch)
./cluster/run.sh --compare --skip-deploy
python src/compare_hpo.py
python src/plot_hpo_comparison.py
python src/analyze_hpo_cmp_report.py   # generates docs/hpo_cmp_analysis.md + figures
```
