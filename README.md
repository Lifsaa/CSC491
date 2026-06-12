# Distributed RL Scaling (Ray RLlib + Nautilus)

We train a PPO agent on `LunarLander-v3` with Ray RLlib and measure how **worker count** and **distribution method** affect training speed and learning quality on NRP Nautilus.

**Active development branch:** `q2-progress` (not merged to `main` yet).

## Repo layout

```
CSC491/
├── src/                  train.py, compare.py, compare_matrix.py, tune_hpo.py
├── configs/              frozen HPO hyperparameters (hpo_params.json)
├── scripts/              local matrix runner, HPO config builder
├── cluster/              run.sh, values.yaml, Dockerfile, SETUP.md
├── results/runs/         grouped experiment outputs
├── docs/                 Q1 reports + charts
└── requirements.txt
```

## Distribution profiles

Three methods, selectable via `--profile`:

| Profile | What it does |
|---------|----------------|
| `baseline` | Q1-style RLlib defaults (no worker-scaled batching) |
| `scaled` | Worker-scaled batch + fixed minibatch=256 (gen3/gen4) |
| `hpo` | Scaled batch + per-worker tuned hyperparameters from `configs/hpo_params.json` |

## Local setup

Python 3.12 recommended.

```bash
python -m venv venv
.\venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

## Run locally

Single run:

```bash
python src/train.py --workers 4 --name salif --profile scaled
python src/train.py --workers 16 --name matrix --profile hpo --iterations 200 --seed 42
```

Full comparison matrix (baseline vs scaled vs hpo):

```bash
python scripts/run_local_matrix.py --all-profiles --workers 4 16 --iterations 30
```

## Run on Nautilus

**Windows first-time setup:**

```powershell
powershell -ExecutionPolicy Bypass -File .\cluster\setup-windows.ps1
# Download kubeconfig from NRP portal -> C:\Users\<you>\.kube\config
powershell -ExecutionPolicy Bypass -File .\cluster\patch-kubeconfig.ps1
powershell -ExecutionPolicy Bypass -File .\cluster\verify-cluster.ps1
```

Full details: [`cluster/SETUP.md`](cluster/SETUP.md). Use **Git Bash** for `run.sh`.

**Recommended Q2 matrix runs** (4w vs 16w, three distribution methods):

```bash
# 1. Baseline (Q1-style)
./cluster/run.sh --name matrix_baseline --profile baseline --workers 4,16 --iterations 30

# 2. Scaled batching (no HPO)
./cluster/run.sh --skip-deploy --name matrix_scaled --profile scaled --workers 4,16 --iterations 30

# 3. HPO-tuned (uses configs/hpo_params.json)
./cluster/run.sh --skip-deploy --name matrix_hpo --profile hpo --workers 4,16 --iterations 200

# 4. Multi-seed (repeat with different seeds)
./cluster/run.sh --skip-deploy --name matrix_hpo_s0 --profile hpo --workers 4,16 --iterations 200 --seed 0
```

Re-tune hyperparameters (optional):

```bash
./cluster/run.sh --tune --workers 1,2,4,8,16
python scripts/build_hpo_config.py long_test(5)   # or copy from a new tune run
```

Cleanup:

```bash
./cluster/run.sh --cleanup
```

## View results

All results:

```bash
python src/compare.py
```

One experiment folder (with 4w vs 16w checkpoint analysis):

```bash
python src/compare_matrix.py matrix_hpo --workers 4 16
python src/compare.py --run matrix_hpo
```

Charts:

```bash
python src/plot_scaling.py
python src/plot_reward_curve.py results/runs/matrix_hpo/4w_cpu_matrix_hpo.json
```
