# HPO Comparison Report: Baseline vs Tuned PPO

**Environment:** LunarLander-v3 · **Algorithm:** PPO · **Iterations:** 30

## Methodology

Results were aggregated across **3 independent repeats** per configuration:

| Arm | Run folders |
|-----|-------------|
| Baseline (default PPO params) | `hpo_cmp_baseline_r1, hpo_cmp_baseline_r2, hpo_cmp_baseline_r3` |
| Tuned (HPO config) | `hpo_cmp_tuned_r1, hpo_cmp_tuned_r2, hpo_cmp_tuned_r3` |

For each worker count (1, 2, 4, 8, 16), metrics are the **mean ± standard deviation** across the three repeats. 
Coefficient of variation (CV) = std / |mean| × 100%. Percent change = (tuned − baseline) / |baseline| × 100%.

> **Note:** Round 3 files use mismatched filenames (`*_r1.json` inside `*_r3/` folders) but contain distinct run data; files were loaded by folder and worker count.

## Per-Worker Summary Tables

### 1 worker

| Metric | Baseline (mean ± std) | Tuned (mean ± std) | Baseline CV% | Tuned CV% | Δ (abs) | Δ (%) | Verdict |
|--------|----------------------|--------------------|--------------|-----------|---------|-------|---------|
| Best reward | 76.38 ± 47.43 | 36.12 ± 66.81 | 62.1% | 185.0% | -40.26 | -52.7% | baseline better |
| Final reward | 41.91 ± 62.80 | -32.15 ± 90.61 | 149.8% | 281.9% | -74.06 | -176.7% | baseline better |
| Avg reward | -32.48 ± 24.14 | -60.75 ± 39.60 | 74.3% | 65.2% | -28.27 | -87.0% | baseline better |
| Success rate (%) | 0.00 ± 0.00 | 0.00 ± 0.00 | — | — | +0.00 | — | tie |
| Wall-clock time (min) | 5.17 ± 1.34 | 5.13 ± 1.48 | 26.0% | 28.9% | -0.04 | -0.7% | tuned better |
| Avg episode length | 315.00 ± 84.35 | 429.87 ± 45.80 | 26.8% | 10.7% | +114.87 | 36.5% | — |
| Iter mean reward | -32.48 ± 24.14 | -60.75 ± 39.60 | 74.3% | 65.2% | -28.27 | -87.0% | baseline better |

### 2 workers

| Metric | Baseline (mean ± std) | Tuned (mean ± std) | Baseline CV% | Tuned CV% | Δ (abs) | Δ (%) | Verdict |
|--------|----------------------|--------------------|--------------|-----------|---------|-------|---------|
| Best reward | 67.35 ± 33.52 | 47.81 ± 4.49 | 49.8% | 9.4% | -19.54 | -29.0% | baseline better |
| Final reward | 46.22 ± 42.17 | -24.19 ± 18.32 | 91.3% | 75.7% | -70.41 | -152.3% | baseline better |
| Avg reward | -48.04 ± 23.38 | -40.41 ± 3.86 | 48.7% | 9.5% | +7.63 | 15.9% | tuned better |
| Success rate (%) | 0.00 ± 0.00 | 0.00 ± 0.00 | — | — | +0.00 | — | tie |
| Wall-clock time (min) | 3.43 ± 1.03 | 4.47 ± 1.06 | 30.0% | 23.7% | +1.04 | 30.4% | baseline better |
| Avg episode length | 281.10 ± 87.73 | 665.30 ± 44.87 | 31.2% | 6.7% | +384.20 | 136.7% | — |
| Iter mean reward | -48.04 ± 23.38 | -40.41 ± 3.86 | 48.7% | 9.5% | +7.63 | 15.9% | tuned better |

### 4 workers

| Metric | Baseline (mean ± std) | Tuned (mean ± std) | Baseline CV% | Tuned CV% | Δ (abs) | Δ (%) | Verdict |
|--------|----------------------|--------------------|--------------|-----------|---------|-------|---------|
| Best reward | 43.66 ± 52.91 | 60.76 ± 1.69 | 121.2% | 2.8% | +17.10 | 39.2% | tuned better |
| Final reward | 28.39 ± 36.98 | 25.91 ± 22.57 | 130.3% | 87.1% | -2.48 | -8.7% | baseline better |
| Avg reward | -60.72 ± 16.47 | -38.26 ± 7.22 | 27.1% | 18.9% | +22.45 | 37.0% | tuned better |
| Success rate (%) | 0.00 ± 0.00 | 0.00 ± 0.00 | — | — | +0.00 | — | tie |
| Wall-clock time (min) | 2.45 ± 0.41 | 2.77 ± 0.54 | 16.9% | 19.6% | +0.32 | 12.9% | baseline better |
| Avg episode length | 217.07 ± 79.85 | 294.83 ± 14.87 | 36.8% | 5.0% | +77.77 | 35.8% | — |
| Iter mean reward | -60.72 ± 16.47 | -38.26 ± 7.22 | 27.1% | 18.9% | +22.45 | 37.0% | tuned better |

### 8 workers

| Metric | Baseline (mean ± std) | Tuned (mean ± std) | Baseline CV% | Tuned CV% | Δ (abs) | Δ (%) | Verdict |
|--------|----------------------|--------------------|--------------|-----------|---------|-------|---------|
| Best reward | 86.09 ± 34.71 | 145.42 ± 46.62 | 40.3% | 32.1% | +59.33 | 68.9% | tuned better |
| Final reward | 72.69 ± 43.01 | 124.80 ± 49.78 | 59.2% | 39.9% | +52.11 | 71.7% | tuned better |
| Avg reward | -36.86 ± 5.75 | 11.61 ± 20.99 | 15.6% | 180.7% | +48.48 | 131.5% | tuned better |
| Success rate (%) | 0.00 ± 0.00 | 0.00 ± 0.00 | — | — | +0.00 | — | tie |
| Wall-clock time (min) | 3.57 ± 0.50 | 3.00 ± 0.04 | 13.9% | 1.3% | -0.58 | -16.1% | tuned better |
| Avg episode length | 315.77 ± 37.01 | 481.20 ± 38.52 | 11.7% | 8.0% | +165.43 | 52.4% | — |
| Iter mean reward | -36.86 ± 5.75 | 11.61 ± 20.99 | 15.6% | 180.7% | +48.48 | 131.5% | tuned better |

### 16 workers

| Metric | Baseline (mean ± std) | Tuned (mean ± std) | Baseline CV% | Tuned CV% | Δ (abs) | Δ (%) | Verdict |
|--------|----------------------|--------------------|--------------|-----------|---------|-------|---------|
| Best reward | 99.53 ± 5.17 | 198.28 ± 12.88 | 5.2% | 6.5% | +98.76 | 99.2% | tuned better |
| Final reward | 91.97 ± 10.50 | 189.09 ± 10.48 | 11.4% | 5.5% | +97.12 | 105.6% | tuned better |
| Avg reward | -13.91 ± 5.01 | 38.64 ± 17.29 | 36.0% | 44.7% | +52.54 | 377.8% | tuned better |
| Success rate (%) | 0.00 ± 0.00 | 3.33 ± 3.35 | — | 100.5% | +3.33 | ∞ | tuned better |
| Wall-clock time (min) | 5.68 ± 0.37 | 5.15 ± 0.90 | 6.5% | 17.5% | -0.54 | -9.4% | tuned better |
| Avg episode length | 411.43 ± 22.56 | 457.30 ± 32.21 | 5.5% | 7.0% | +45.87 | 11.1% | — |
| Iter mean reward | -13.91 ± 5.01 | 38.64 ± 17.29 | 36.0% | 44.7% | +52.54 | 377.8% | tuned better |

## Overall Comparison (Aggregated Across Worker Counts)

| Workers | Metric | Baseline avg | Tuned avg | Difference | % change |
|---------|--------|--------------|-----------|------------|----------|
| 1 | Best reward | 76.38 | 36.12 | -40.26 | -52.7% |
| 1 | Final reward | 41.91 | -32.15 | -74.06 | -176.7% |
| 1 | Avg reward | -32.48 | -60.75 | -28.27 | -87.0% |
| 1 | Success rate (%) | 0.00 | 0.00 | +0.00 | — |
| 1 | Wall-clock time (min) | 5.17 | 5.13 | -0.04 | -0.7% |
| 2 | Best reward | 67.35 | 47.81 | -19.54 | -29.0% |
| 2 | Final reward | 46.22 | -24.19 | -70.41 | -152.3% |
| 2 | Avg reward | -48.04 | -40.41 | +7.63 | 15.9% |
| 2 | Success rate (%) | 0.00 | 0.00 | +0.00 | — |
| 2 | Wall-clock time (min) | 3.43 | 4.47 | +1.04 | 30.4% |
| 4 | Best reward | 43.66 | 60.76 | +17.10 | 39.2% |
| 4 | Final reward | 28.39 | 25.91 | -2.48 | -8.7% |
| 4 | Avg reward | -60.72 | -38.26 | +22.45 | 37.0% |
| 4 | Success rate (%) | 0.00 | 0.00 | +0.00 | — |
| 4 | Wall-clock time (min) | 2.45 | 2.77 | +0.32 | 12.9% |
| 8 | Best reward | 86.09 | 145.42 | +59.33 | 68.9% |
| 8 | Final reward | 72.69 | 124.80 | +52.11 | 71.7% |
| 8 | Avg reward | -36.86 | 11.61 | +48.48 | 131.5% |
| 8 | Success rate (%) | 0.00 | 0.00 | +0.00 | — |
| 8 | Wall-clock time (min) | 3.57 | 3.00 | -0.58 | -16.1% |
| 16 | Best reward | 99.53 | 198.28 | +98.76 | 99.2% |
| 16 | Final reward | 91.97 | 189.09 | +97.12 | 105.6% |
| 16 | Avg reward | -13.91 | 38.64 | +52.54 | 377.8% |
| 16 | Success rate (%) | 0.00 | 3.33 | +3.33 | ∞ |
| 16 | Wall-clock time (min) | 5.68 | 5.15 | -0.54 | -9.4% |

## Best Worker Count

- **Best baseline best_reward:** 16 workers (99.53)
- **Best tuned best_reward:** 16 workers (198.28)
- **Best tuned final_reward:** 16 workers (189.09)

## Key Findings

### Does tuning consistently improve performance?

Across reward-related metrics (best, final, avg, success rate, iter mean), **tuned wins 17/30** comparisons, baseline wins 9/30, ties 4/30.

### Scaling behavior

- **1w:** tuned best reward regresses vs baseline (-52.7%)
- **2w:** tuned best reward regresses vs baseline (-29.0%)
- **4w:** tuned best reward improves vs baseline (39.2%)
- **8w:** tuned best reward improves vs baseline (68.9%)
- **16w:** tuned best reward improves vs baseline (99.2%)

### Anomalies and variance

- **1w best_reward:** High run-to-run variance in baseline (CV=62.1%)
- **1w best_reward:** High run-to-run variance in tuned (CV=185.0%)
- **1w final_reward:** High run-to-run variance in baseline (CV=149.8%)
- **1w final_reward:** High run-to-run variance in tuned (CV=281.9%)
- **2w final_reward:** High run-to-run variance in baseline (CV=91.3%)
- **2w final_reward:** High run-to-run variance in tuned (CV=75.7%)
- **4w best_reward:** High run-to-run variance in baseline (CV=121.2%)
- **4w final_reward:** High run-to-run variance in baseline (CV=130.3%)
- **4w final_reward:** High run-to-run variance in tuned (CV=87.1%)
- **8w final_reward:** High run-to-run variance in baseline (CV=59.2%)

**Elevated run-to-run variance (CV > 30%):**
- 1w baseline best_reward: CV=62.1%
- 1w baseline final_reward: CV=149.8%
- 1w tuned best_reward: CV=185.0%
- 1w tuned final_reward: CV=281.9%
- 2w baseline best_reward: CV=49.8%
- 2w baseline final_reward: CV=91.3%
- 2w tuned final_reward: CV=75.7%
- 4w baseline best_reward: CV=121.2%
- 4w baseline final_reward: CV=130.3%
- 4w tuned final_reward: CV=87.1%
- 8w baseline best_reward: CV=40.3%
- 8w baseline final_reward: CV=59.2%
- 8w tuned best_reward: CV=32.1%
- 8w tuned final_reward: CV=39.9%

## Visualizations

### Best reward scaling

![Best reward scaling](hpo_cmp_best_reward_scaling.png)

### Final reward scaling

![Final reward scaling](hpo_cmp_final_reward_scaling.png)

### Success rate scaling

![Success rate scaling](hpo_cmp_success_rate_scaling.png)

### Wall-clock time scaling

![Wall-clock time scaling](hpo_cmp_time_scaling.png)

### Best reward bar chart

![Best reward bar chart](hpo_cmp_best_reward_bars.png)

### Final reward bar chart

![Final reward bar chart](hpo_cmp_final_reward_bars.png)

## Raw Repeat Values (Best Reward)

| Workers | Baseline r1 | r2 | r3 | Tuned r1 | r2 | r3 |
|---------|-------------|----|----|----------|----|----|
| 1 | 97.17 | 109.86 | 22.10 | 96.37 | 47.72 | -35.74 |
| 2 | 90.62 | 82.50 | 28.93 | 42.68 | 51.04 | 49.72 |
| 4 | 100.48 | 34.72 | -4.21 | 59.68 | 59.89 | 62.71 |
| 8 | 83.42 | 122.05 | 52.79 | 122.05 | 115.11 | 199.10 |
| 16 | 101.72 | 103.24 | 93.62 | 183.96 | 208.92 | 201.97 |

---
*Generated by `src/analyze_hpo_cmp_report.py`*