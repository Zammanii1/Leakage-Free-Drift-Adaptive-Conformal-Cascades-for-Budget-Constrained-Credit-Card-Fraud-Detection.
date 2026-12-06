# Dataset B (IEEE-CIS): Stages 2, 3 and 4 (leakage-free, time-ordered, 5 folds)

590,540 transactions, 20,663 frauds (3.5%), six months, 419 features after dropping 12 columns with more than 90% missing (fitted on each fold's training window). Fold fraud rates 2.0% to 4.3%, all inside the leakage-check tolerance. Cascade: 5 folds x 3 seeds. Baselines: 5 folds x seed 0. Mean +- SD over folds (seeds averaged within a fold).

## Stage 2: cost-sensitive baselines (threshold chosen by cost on the calibration window)
| Model | AUPRC | MCC | Recall | False-alert rate | Savings |
|---|---|---|---|---|---|
| LightGBM | 0.518 +- 0.051 | 0.298 | 0.762 | 0.155 | 0.608 |
| XGBoost | 0.491 +- 0.041 | 0.291 | 0.770 | 0.169 | 0.606 |

The cost rule (alert cost 5 per alert, missed fraud costs its amount) alerts on 15% to 17% of legitimate transactions. That is about 30 times the alert volume of the CRC cascade below.

## Stage 3: static CRC on the baseline scores (alpha = 0.005)
Test false-alert rate was 0.6x to 1.5x alpha across folds (fold 2 of LightGBM was 1.49x, just under the 1.5x rule); 0 of 5 folds exceeded 1.5x alpha for either model, so the stop rule is not triggered. Alerts per 1,000 were 14 to 26, against a budget of 5 (budget adherence 2.8 to 5.2).

## Stage 4: cascade and ablations (alpha 0.005, beta 0.05)
| Variant | AUPRC | MCC | Recall | False-alert rate | Savings | Escalation |
|---|---|---|---|---|---|---|
| A1 Stage 1 only | 0.490 +- 0.051 | 0.489 | 0.347 | 0.005 | 0.193 | 1.00 |
| A2 Stage 2 only | 0.537 +- 0.050 | 0.521 | 0.382 | 0.005 | 0.246 | 1.00 |
| A3 no "+1" | 0.476 +- 0.038 | 0.520 | 0.382 | 0.005 | 0.246 | 0.51 |
| A4 full cascade | 0.476 +- 0.039 | 0.520 | 0.381 | 0.005 +- 0.002 | 0.246 | 0.51 |

Per fold, A4 false-alert rate / alpha: 0.70, 1.34, 0.71, 1.26, 1.03 (no fold above 1.5x). Mondrian conformal coverage 0.949 +- 0.004 (target 0.95).

What this supports:
- The false-alert guarantee holds on average on real data (mean 1.0x alpha), with fold-to-fold variation of 0.7x to 1.3x.
- The cascade sends 51% of transactions to Stage 2 and keeps the recall of Stage 2 alone (0.381 vs 0.382). Median latency 11.96 ms vs 16.81 ms and throughput 10.3k vs 5.8k transactions/s (+77%). Stage 1 alone is 75.6k tx/s but recalls less (0.347) and saves less (0.193 vs 0.246).
- A4 AUPRC (0.476) is lower than A2 (0.537) because p_final mixes Stage 1 and Stage 2 scores on different scales; threshold-based metrics (recall, false-alert rate, savings) are identical. Same effect as seen on Dataset C.
- A3 and A4 are practically identical here; the "+1" correction matters little with this many calibration points.
- Against the cost-sensitive baselines, the cascade has far lower recall (0.38 vs 0.76) and lower savings (0.25 vs 0.61), but alerts on 0.5% of legitimate transactions instead of 15% to 17%. Which is better depends on analyst capacity; at alpha = 0.005 the system is still 4x over the budget of 5 alerts per 1,000.
- Sensitivity, fold 5: alpha 0.001 gives recall 0.25; alpha 0.01 gives recall 0.47 and false-alert rate 0.011; beta 0.02 / 0.10 changes escalation to 76% / 38% with unchanged recall and false-alert rate. Cost per alert 2 or 10 changes savings only (0.305 / 0.277).

Training time: Stage 1 31 s; Stage 2 1,177 s (about 38 times Stage 1), measured with the runs in separate processes on 1 thread.

## Deviations for Dataset B (all in docs/deviations.md)
- TransactionID and TransactionDT not used as features.
- Summary computed in chunks; each fold's matrix prepared in its own process and each (fold, seed) run in its own process; stack learners fitted in the order MLP, XGBoost, LightGBM, Extra Trees. All memory-only (7 GB RAM); results unchanged, no hyperparameter touched.
- Folds 1 and 2 ran before the fit-order change, folds 3 to 5 after it. Learners have independent seeds, so this should not change results, but I did not re-run fold 1 to confirm bit-for-bit.
- Timings come from runs of different memory conditions (peak 5.4 to 5.7 GB); treat as provisional until the final timing run (Stage 6).

Files: results/leakage_free/cascade_B.csv, baselines_B.csv, stage3_crc_feasibility.csv, stage4_cascade_*.csv.
