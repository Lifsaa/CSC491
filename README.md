# Distributed RL on LunarLander

We're training a PPO agent to land a spacecraft (LunarLander-v3) using Ray RLlib, then seeing how throwing more workers at it changes things. Each person runs the same experiment on their machine so we can compare scaling across different hardware.

## What's in here

```
CSC491/
├── src/
│   ├── train.py       # the main training script
│   ├── compare.py     # reads result files and prints a summary table
│   └── demo.py        # just watch the lander do its thing (random agent)
├── results/           # JSON output from each run (push these!)
├── docs/              # reports
├── requirements.txt
└── README.md
```

## Getting started

You'll need Python 3.12. Set up a virtual environment and install deps:

```bash
python3.12 -m venv venv

# activate it
# Windows:
.\venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

## Running the baseline (~25 min)

Run all 3 configs back to back. Replace `yourname` with your actual name:

**Mac/Linux:**
```bash
python src/train.py --workers 1 --name yourname && python src/train.py --workers 2 --name yourname && python src/train.py --workers 4 --name yourname
```

**Windows PowerShell:**
```powershell
python src/train.py --workers 1 --name yourname; python src/train.py --workers 2 --name yourname; python src/train.py --workers 4 --name yourname
```

This runs 1, 2, and 4 workers sequentially. Each run is about 5-10 minutes. Results save to `results/` automatically, named like `4w_cpu_yourname.json`.

If you just want to see what the environment looks like:
```bash
python src/demo.py
```

## Comparing results

After everyone runs, pull the latest and check how things stack up:

```bash
git pull
python src/compare.py
```

This reads all the JSONs in `results/` and prints a table. You'll see everyone's hardware, timing, and rewards side by side.

## Sharing your results

Once you've run the baseline:

```bash
git add results/
git commit -m "baseline results from yourname"
git push
```

## Extra flags

```bash
# more or fewer iterations (default is 30)
python src/train.py --workers 2 --name yourname --iterations 50

# force CPU even if you have a GPU
python src/train.py --workers 1 --name yourname --no-cuda
```

## Dependencies

- Python 3.12
- Ray RLlib (distributed RL framework)
- Gymnasium (LunarLander-v3 environment)
- PyTorch (neural network backend)

Everything's in `requirements.txt`.
