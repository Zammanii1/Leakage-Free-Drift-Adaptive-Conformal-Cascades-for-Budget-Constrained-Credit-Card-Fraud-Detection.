# Stage 4 report: full cascade and ablations A1-A4 (Test 1, Datasets A and C)

Leakage-free forward-chaining protocol, 5 folds, seeds 0-2, every fold passed the four-condition leakage check inside the run.
alpha = 0.005, beta = 0.05, epsilon = 0.05, alert cost 5, budget 5 per 1,000. All thresholds and conformal quantiles use the calibration window only.
Variants: **A1** Stage 1 (LightGBM) only with a CRC alert threshold; **A2** Stage 2 (time-ordered stack of Extra Trees, LightGBM, XGBoost, MLP + logistic meta-learner) only; **A3** cascade with plain empirical quantile thresholds (no "+1"); **A4** full cascade (CRC tau1 + tau2).
Dataset B is not included yet (files not available). Mean +/- SD across the five folds (seeds averaged within each fold first).

## Results
| Dataset | Variant | AUPRC | MCC | Recall | False-alert rate | Folds with FAR > 1.5 x alpha | Escalated | Throughput (tx/s) | Set coverage |
|---|---|---|---|---|---|---|---|---|---|
| A | A1 | 0.263 +/- 0.176 | 0.266 | 0.635 | 0.008 | 1 | 100% | 137,033 | 0.950 |
| A | A2 | 0.788 +/- 0.090 | 0.372 | 0.851 | 0.007 | 1 | 100% | 17,326 | 0.924 |
| A | A3 | 0.762 +/- 0.103 | 0.357 | 0.808 | 0.007 | 1 | 92% | 16,084 | 0.930 |
| A | **A4** | 0.770 +/- 0.108 | 0.366 | 0.826 | 0.007 | 1 | 94% | 16,084 | 0.929 |
| C | A1 | 0.638 +/- 0.165 | 0.590 | 0.550 | 0.008 | 2 | 100% | 162,244 | 0.932 |
| C | A2 | 0.644 +/- 0.180 | 0.582 | 0.539 | 0.008 | 2 | 100% | 10,568 | 0.937 |
| C | A3 | 0.558 +/- 0.199 | 0.582 | 0.539 | 0.008 | 2 | 67% | 13,933 | 0.950 |
| C | **A4** | 0.558 +/- 0.199 | 0.582 +/- 0.120 | 0.539 +/- 0.169 | 0.008 +/- 0.004 | 2 | 67% +/- 9% | 13,933 | 0.950 +/- 0.002 |

Full tables: results/leakage_free/stage4_cascade_mean_sd.csv, stage4_cascade_per_fold.csv, stage4_cascade_per_run.csv, stage4_sensitivity_fold5.csv.

## Findings
1. **The false-alert guarantee holds when the data do not drift, and breaks when they do.** FAR / alpha for A4: Dataset A folds 0.74-1.01 on folds 2-5 but 3.65 on fold 1; Dataset C 1.12, 0.86, **3.03, 1.68**, 1.14. The two Dataset C failures are the folds whose calibration block contains or follows the drift onset (day 120). Stage 2 alone (A2) fails on the same folds, so this is a property of the data, not of the cascade. This is the case for the drift stage (Stage 5). Why Dataset A fold 1 fails was not investigated.
2. **Dataset C: the cascade is faster than the stack alone with the same alert decisions.** Only 53-74% of transactions are escalated (67% on average) and throughput rises from 10,568 to 13,933 transactions per second (+32%; +58% on fold 5). Recall is identical to A2 in all 15 runs and the alert count is identical in 11 of 15. The Stage 1 miss rate on test frauds averages 5.2% against beta = 5% (fold 2, which contains the drift onset, reaches 7.3%).
3. **Dataset C: the stack adds nothing over Stage 1.** A1 (one LightGBM with a CRC threshold) matches A2 on AUPRC, MCC and recall (0.638 vs 0.644, 0.590 vs 0.582, 0.550 vs 0.539) at about 15 times the throughput (162,244 vs 10,568 tx/s) and 0.6 ms single-row latency against 17.8 ms. Training Stage 2 takes about 808 s against 14 s for Stage 1.
4. **Dataset A: the stack matters, the cascade does not save work.** A1 AUPRC 0.26 vs A2 0.79. But with only 24-91 frauds in each calibration window the CRC rule allows almost no missed frauds, so tau1 is about 0 and 84-99.8% of transactions are escalated; throughput is no better than the stack alone (16,084 vs 17,326), and A4 is slightly below A2 on AUPRC (0.770 vs 0.788) and recall (0.826 vs 0.851).
5. **The AUPRC of the cascade on Dataset C (0.558) is lower than A2 (0.644) only because of how the final score is built** (s2 if escalated, otherwise s1, two scales mixed). The decisions are the same (finding 2), so the decision metrics (recall, MCC, FAR, savings) are the ones to quote for the cascade. I did not test this explanation beyond that equality.
6. **The "+1" correction (A3 vs A4) changes little** with these calibration sizes: Dataset A recall 0.808 vs 0.826; Dataset C identical.
7. **Conformal sets.** Class-conditional coverage is close to the 0.95 target for A4 on Dataset C (0.950 +/- 0.002, including the drift folds) and 0.929 on Dataset A (0.83 on fold 1). But many sets contain both labels (65% on Dataset C, 24% on Dataset A), so the sets say "uncertain" often.
8. **Budget.** Alerts per 1,000 transactions for A4: Dataset A about 4-6 on folds 2-5 (adherence 0.85-1.19) but 21 on fold 1 (4.2); Dataset C 12.5 to 38 (adherence 2.5 on folds 1-2, 5.8-7.6 on folds 3-5). The budget b = 5 cannot be met when 1-5% of transactions are fraud (see the Stage 3 decision still open).
9. **Sensitivity (fold 5, seed 0).** alpha = 0.001 gives FAR 0.0010 (A) and 0.0011 (C) with recall 0.73 and 0.39; alpha = 0.01 gives FAR 0.0097 and 0.0109 with recall 0.82 and 0.84. On Dataset C a looser beta = 0.10 escalates only 12.7% of transactions with unchanged recall and FAR (0.701, 0.0057) against 53.5% at beta = 0.05; a stricter beta = 0.02 escalates 81.7%. Single fold, so only an indication.

## What this means for the thesis claims
- Supported: leakage-free evaluation changes the picture completely; CRC controls false alerts when there is no drift (Dataset A folds 2-5, Dataset C folds 1, 2, 5); it fails under drift; the cascade removes about a third of the Stage 2 work on Dataset C without changing decisions.
- Not supported: that the cascade improves accuracy over the best simple model. On Dataset C, A1 is as accurate and far cheaper; on Dataset A the cascade escalates nearly everything. Chapter 4 must say this plainly. The remaining contributions are the guarantees, the leakage analysis and (Stage 5) the drift handling.

## Deviations and caveats (details in docs/deviations.md)
- LightGBM reg_lambda = 1.0 (Stage 1 and the stack's LightGBM). Stage 1, LightGBM and XGBoost are fitted once per fold and shared across seeds (verified deterministic at these settings); Extra Trees, the MLP and the logistic meta-learner use seeds 0, 1, 2. Seed SD of A4 AUPRC within a fold is small (about 0.008 on Dataset A).
- The MLP's early stopping uses sklearn's random 10% hold-out inside the training window (training data only).
- Timing is provisional (single run per fold, 2-core workspace, n_jobs = 1). Median latency of the cascade is measured on the first 1,000 test rows, of which 66% are escalated, so the median includes a Stage 2 call; throughput is the cleaner efficiency measure. Memory is not yet measured. Final timing in Stage 6.
- Test windows of Dataset A hold 22-91 frauds, so per-fold values are noisy.
