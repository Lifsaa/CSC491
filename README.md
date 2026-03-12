# Distributed RL Scaling (Ray RLlib + Nautilus)

We train a PPO agent on `LunarLander-v3` with Ray RLlib and measure what changes when we scale workers on NRP Nautilus.

## Repo layout

```
CSC491/
├── src/                  train.py, compare.py, plot_scaling.py, demo.py
├── cluster/              run.sh, values.yaml, SETUP.md
├── results/              JSON outputs (local + Nautilus)
├── docs/                 reports + charts
├── requirements.txt
└── README.md
```

## Local setup

Python 3.12 recommended.

```bash
python -m venv venv
```

Activate it:

```bash
# Windows
.\venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

Install deps:

```bash
pip install -r requirements.txt
```

## Run locally

```bash
python src/train.py --workers 1 --name yourname
python src/train.py --workers 4 --name yourname
```

Results land in `results/` as `4w_cpu_yourname.json`.

## Run on Nautilus

First-time setup (kubectl + helm + OIDC): see [`cluster/SETUP.md`](cluster/SETUP.md).

Run the full Nautilus pipeline:

```bash
./cluster/run.sh
```

Useful flags:

```bash
./cluster/run.sh --skip-deploy   # reuse an existing cluster
./cluster/run.sh --cleanup       # tear down the cluster
```

What these files do:

- **`cluster/values.yaml`**: the Ray cluster shape (head/worker resources + 16 worker pods).
- **`cluster/run.sh`**: deploys the cluster, installs deps on all pods, runs 1/2/4/8/16 worker experiments, then pulls JSON results back into `results/`.

## View results

```bash
python src/compare.py
```

## Make the charts

```bash
python src/plot_scaling.py
```

