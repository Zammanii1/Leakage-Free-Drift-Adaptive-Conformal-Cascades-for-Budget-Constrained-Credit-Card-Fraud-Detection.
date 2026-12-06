#!/bin/bash
# Test 3 on Dataset B, seeds one after another (memory). Resumable (model scores and finished policy/seed pairs are cached).
cd "$(dirname "$0")/.."
for s in 0 1 2; do
  python -W ignore scripts/stage5_stream.py B --seeds $s >> results/drift/run_B_stage5.log 2>&1
done
