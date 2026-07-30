# Benchmark data

This directory separates the benchmark data used in the reports from output produced by new experiments.

`benchmarks/scaling/` contains the recorded 1, 2, 4, 8, and 16-worker Nautilus runs used in the distributed scaling report.

`benchmarks/hpo/` contains three matched repeats for the baseline and tuned PPO configurations. These files support the HPO comparison report and its charts.

New training output is written to `runs/`. Ray Tune writes its working state to `ray_tune/`. Both directories are ignored by Git because they can grow quickly and are not part of the curated benchmark set.
