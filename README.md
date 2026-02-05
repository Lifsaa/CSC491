# Distributed RL on LunarLander

Training a PPO agent on LunarLander-v3 using Ray RLlib. Exploring how distributed training (parallel workers) affects learning speed and stability.

## Project Structure

```
CSC491/
├── src/                # Source code
│   ├── train.py        # Main training script
│   └── demo.py         # Environment demo
├── results/            # Experiment outputs
│   └── baseline_1worker.json
├── docs/               # Reports & documentation
│   └── 01_baseline.md
├── README.md
└── requirements.txt
```

## Quick Start

```bash
# Setup (one time)
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt

# Run training
python src/train.py

# Or just watch the environment
python src/demo.py
```

## Configuration

Edit the top of `src/train.py`:

```python
NUM_WORKERS = 1      # parallel environments (1, 2, 4, 8...)
NUM_ITERATIONS = 30  # training iterations
```

More workers = faster experience collection.

## Results

Training outputs go to `results/` folder as JSON files with:
- Reward per iteration
- Episode length
- Wall-clock time
- Success rate (reward > 200)

## Dependencies

- Python 3.12
- Ray RLlib
- Gymnasium (LunarLander)
- PyTorch
