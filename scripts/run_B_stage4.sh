#!/bin/bash
# Dataset B cascade, one (fold, seed) per process (memory). Resumable: finished (fold, seed) pairs are skipped.
# The feature matrix of each fold is prepared once in its own process (scripts/prepare_B_fold.py).
cd "$(dirname "$0")/.."
for f in 3 4 5; do
  [ -f data/processed/B_fold$f/X.npy ] || python -W ignore scripts/prepare_B_fold.py $f >> results/leakage_free/run_B_stage4.log 2>&1
  for s in 0 1 2; do
    python -W ignore scripts/stage4_cascade.py B --seeds $s --folds $f >> results/leakage_free/run_B_stage4.log 2>&1
  done
done
