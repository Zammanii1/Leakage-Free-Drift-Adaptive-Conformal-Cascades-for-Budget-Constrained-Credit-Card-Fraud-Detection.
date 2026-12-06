# Stage 5 report: streaming drift experiment (Test 3), seeds 0, 1, 2

Datasets A and C complete (3 seeds each). Dataset B pending. Design details fixed in settings.yaml (`stream_design`) before any stream was run. Recovery time uses the methodology rule only (3 consecutive batches with false-alert rate <= alpha and recall >= 90% of pre-drift recall); the tolerant variant I had added earlier is removed from this report.

## Dataset C (drift at stream batch 29), mean +- SD over 3 seeds

| Policy | Recall (whole stream) | Recall after drift | False-alert rate after drift (target 0.005) | Savings | Recal. | Retrain. | Detection delay (batches) | Recovery (batches) | Compute (s) |
|---|---|---|---|---|---|---|---|---|---|
| P1 static | 0.452 +- 0.003 | 0.425 | 0.0156 | 0.464 | 0 | 0 | 6.7 +- 1.5 | never | 437 |
| P2 periodic recal | 0.412 +- 0.000 | 0.381 | 0.0070 | 0.428 | 13 | 0 | n/a | never | 437 |
| P3 periodic retrain | 0.591 +- 0.004 | 0.576 | 0.0078 | 0.630 | 0 | 6 | n/a | 54.7 +- 7.5 | 3708 |
| P4 proposed | 0.590 +- 0.022 | 0.575 | 0.0067 | 0.629 | 22.3 | 2.3 | 7.0 +- 2.0 | 48.0 +- 10.1 | 1707 |

Pre-drift recall was about 0.76 for every policy.

What the results support:
- Drift hurts a static system: recall falls from 0.76 to 0.42 and the false-alert rate after the drift is 3.1x alpha (P1).
- Recalibration alone (P2) lowers the false-alert rate to 1.4x alpha but recall stays at 0.38. The models become stale, so retraining is needed to recover recall.
- P4 matches P3 on recall (0.590 vs 0.591) and savings (0.629 vs 0.630) with 46% of the compute (1707 s vs 3708 s) and a slightly lower false-alert rate. Across the 3 seeds P4's recall varies more (SD 0.022 vs 0.004). The earlier seed-0-only impression that P3 was clearly better in recall does not hold over three seeds.
- The monitor signalled 5 to 9 batches after the drift. In 1 of the 3 seeds (seed 2) it also signalled once before the drift (a false signal), so the pre-drift false signal rate is not zero.
- No policy keeps the false-alert rate at or below alpha: after the drift, all four stay above alpha (1.3x to 3.1x). Strict recovery happens only for P3 and P4 (after about 46 to 59 batches, i.e. roughly half the post-drift stream), and never for P1 and P2.
- Differences between P3 and P4 recovery (54.7 vs 48.0 batches) are within the seed spread; this is not evidence that P4 recovers faster.

## Dataset A (no injected drift; 24 hourly batches), mean +- SD over 3 seeds

| Policy | Recall | False-alert rate | Savings | Recal. / retrain. | Compute (s) |
|---|---|---|---|---|---|
| P1 | 0.771 +- 0.007 | 0.0126 +- 0.0009 | 0.301 | 0 / 0 | 56 |
| P2 | 0.765 +- 0.003 | 0.0051 +- 0.0002 | 0.471 | 3 / 0 | 56 |
| P3 | 0.828 +- 0.007 | 0.0081 +- 0.0003 | 0.531 | 0 / 1 | 122 |
| P4 | 0.823 +- 0.007 | 0.0064 +- 0.0001 | 0.454 | about 12 / 0 | 56 |

Dataset A has no known drift date, so detection delay and recovery time are not defined for it. Static thresholds drift to 2.5x alpha over the 24 hours; P4 recalibrates about 12 times in 24 batches, so the monitor fires often on small hourly batches.

## Limits
- One simulated drift scenario (values fixed a priori, not tuned).
- Seeds change the stack models only; the stream is the same, so the SD does not include data variation.
- Dataset B not yet run.

Files: results/drift/stream_{A,C}_summary.csv, _batches.csv, _policy_table.csv, stream_{A,C}_plot.png; scripts/stage5_stream.py, stage5_summary.py.
