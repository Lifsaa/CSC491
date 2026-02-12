# Baseline Training Report

**Team**: Salif Sanogo, Thomas Hagos, Kyle Wong  
**Course**: CSC 491  
**Date**: February 2026

---

## Overview

We ran our first set of local baseline experiments to measure how worker count affects training speed. The goal: establish numbers we can compare against when teammates run the same configs on different hardware, and eventually when we move to NRP Nautilus for real distributed training.

---

## Hardware

| Spec | Value |
|------|-------|
| OS | Windows 11 |
| CPU | AMD (16 cores) |
| RAM | 15.2 GB |
| GPU | Not used (CPU-only training) |
| Python | 3.12.10 |

---

## Scaling Results

We ran PPO on LunarLander-v3 with 1, 2, and 4 workers, 30 iterations each.

| Workers | Training Time | Speedup vs 1w | Best Reward | Final Reward | Avg Iter Time |
|---------|--------------|----------------|-------------|--------------|---------------|
| 1 | 10.4 min | 1.0x | +111 | +71 | ~20s |
| 2 | 8.1 min | 1.3x | +88 | -27 | ~16s |
| 4 | 5.0 min | 2.1x | +125 | +115 | ~10s |

Going from 1 to 4 workers roughly halved training time. That's a 2.1x speedup, not 4x — which makes sense because all workers share the same CPU and memory. There's overhead from coordinating workers and they're competing for resources.

Per-iteration time tells the cleaner story: ~20s with 1 worker drops to ~10s with 4 workers. More workers collect experience faster, so each training step finishes sooner.

---

## Learning Quality

All three configs show the agent learning. Rewards start around -150 to -210 (crashing) and climb into positive territory by iteration 20-25. None hit the +200 "solved" threshold, but that's expected — 30 iterations isn't enough for full convergence.

The key observation: **more workers didn't hurt learning quality**. The agent learns just as well (or slightly better) with 4 workers as with 1. It just does it faster.

The 2-worker run had a lower final reward (-27) compared to 1-worker (+71) and 4-worker (+115), but it still peaked at +88. This kind of run-to-run variance is normal in RL — the agent explores randomly and sometimes finds better strategies.

---

## Open Questions

These results are from one machine. We don't know yet:

1. **Does hardware change the scaling?** Thomas and Kyle are running the same experiment on Mac Pros. If they see a different speedup ratio, that tells us CPU architecture matters for local parallelism.

2. **Where does local scaling max out?** We tested up to 4 workers on 16 cores. On Nautilus with separate machines, the bottleneck shifts from CPU sharing to network communication.

3. **What happens with more training?** At 100+ iterations, the agent should reach +200 (solved). Does the speedup hold at longer training runs?

---

## Next Steps

- Collect results from Thomas and Kyle on Mac Pros
- Compare scaling across hardware using `compare.py`
- Begin NRP Nautilus setup for real distributed experiments
- Run longer training (100+ iterations) to test convergence
