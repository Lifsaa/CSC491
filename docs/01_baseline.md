# Baseline Training Report

**Team**: Salif Sanogo, Thomas Hagos, Kyle Wong  
**Course**: CSC 491  
**Date**: February 2026

---

## Background

### What is Reinforcement Learning?

Reinforcement learning (RL) is a type of machine learning where an agent learns to make decisions by interacting with an environment. The agent takes actions, observes outcomes, and receives rewards. Over time, it learns a policy (strategy) that maximizes cumulative reward.

### The LunarLander Environment

LunarLander-v3 is a classic RL benchmark from OpenAI Gymnasium. The task: land a spacecraft safely between two flags on a landing pad.

**What the agent sees** (8 observations):
- Position (x, y)
- Velocity (horizontal, vertical)
- Angle and angular velocity
- Whether each leg is touching ground

**What the agent can do** (4 actions):
- Do nothing
- Fire left engine
- Fire main engine
- Fire right engine

**Score interpretation**:
| Score Range | Meaning |
|-------------|---------|
| -200 to -100 | Crashing, no control |
| -100 to 0 | Some control, not landing |
| 0 to +100 | Controlled descent, landing attempts |
| +100 to +200 | Good landings with some issues |
| **+200 and above** | **Successful, controlled landing** |

The environment is considered "solved" when the agent consistently achieves +200 or higher.

### Tech Stack
| Component | Technology |
|-----------|------------|
| Distributed RL | Ray RLlib 2.53 |
| Environment | Gymnasium (LunarLander-v3) |
| Neural network | PyTorch |
| Language | Python 3.12 |

---

## Baseline Experiment

### Configuration
| Parameter | Value |
|-----------|-------|
| Environment | LunarLander-v3 |
| Algorithm | PPO |
| Workers | 1 (single process) |
| Iterations | 30 |
| Training time | ~10 minutes |

### Results

| Metric | Value | Interpretation |
|--------|-------|----------------|
| Starting reward | -220 | Random crashing |
| Final reward | +39 | Controlled flight, landing attempts |
| Best reward | +65 | Best single iteration |
| Total improvement | +285 points | Significant learning |
| Success rate | 0% | Not yet reaching +200 threshold |

### Learning Progression

```
Iteration   Reward    What's Happening
---------   ------    ----------------
1           -220      Random actions, immediate crash
5           -107      Learning to fire engines
10          -62       Controlled hovering
16          -25       Approaching landing zone
22          -8        Near-controlled descent
26          +19       First positive! Attempting landing
29          +65       Best performance
30          +39       Final (some variance is normal)
```

### Analysis

1. **Clear learning signal** - Reward improved consistently from -220 to +65
2. **Not converged** - Agent hasn't reached +200 (successful landing) yet
3. **Needs more training** - 30 iterations shows learning, ~100-200 needed for mastery
4. **Baseline established** - 10 min with 1 worker = reference for distributed speedup

---

## Next Steps

| Task | Purpose |
|------|---------|
| **Scale workers (2, 4, 8)** | Measure speedup from parallelism |
| **Run 100+ iterations** | Reach convergence (+200 reward) |
| **Plot learning curves** | Visualize reward over time |
| **Compare worker configs** | Analyze distributed efficiency |
