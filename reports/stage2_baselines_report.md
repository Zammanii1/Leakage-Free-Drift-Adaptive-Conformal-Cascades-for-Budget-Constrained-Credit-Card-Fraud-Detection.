# Stage 2 report: leakage-free baselines (Datasets A and C)

Cost-sensitive LightGBM and XGBoost, Stage 2 hyperparameters, scale_pos_weight = n_legitimate / n_fraud in the training window.
Five forward-chaining folds (train B1..Bk, calibrate on the next block, test on the one after). Threshold chosen on the calibration window by minimising
cost = sum of amounts of missed frauds + 5 x number of alerts. The leakage check ran inside the runner on every fold: **10 of 10 folds leakage-free**.
Dataset B is not included yet (files not available).

## Mean +/- SD across the five folds
| Dataset | Model | AUPRC | MCC | Recall | False-alert rate | Recall @0.1% FPR | Savings |
|---|---|---|---|---|---|---|---|
| A (ULB) | LightGBM | 0.440 +/- 0.160 | 0.550 +/- 0.205 | 0.762 +/- 0.089 | 0.002 +/- 0.002 | 0.586 +/- 0.333 | 0.499 +/- 0.234 |
| A (ULB) | XGBoost | 0.779 +/- 0.062 | 0.607 +/- 0.206 | 0.767 +/- 0.068 | 0.001 +/- 0.001 | 0.782 +/- 0.042 | 0.563 +/- 0.324 |
| C (simulated) | LightGBM | 0.633 +/- 0.189 | 0.559 +/- 0.184 | 0.674 +/- 0.217 | 0.032 +/- 0.033 | 0.393 +/- 0.143 | 0.704 +/- 0.231 |
| C (simulated) | XGBoost | 0.617 +/- 0.172 | 0.555 +/- 0.173 | 0.689 +/- 0.209 | 0.034 +/- 0.034 | 0.332 +/- 0.106 | 0.713 +/- 0.222 |

Per-fold values: results/leakage_free/stage2_baselines_per_fold.csv. Scores are saved in results/leakage_free/scores/ for Stage 3.

## What the results show
1. **Honest scores are far below the perfect scores in the leaky protocol.** Best leakage-free AUPRC on Dataset A is about 0.78 (XGBoost), not 1.0. The exact inflation is computed in Stage 6.
2. **Dataset A test windows contain only 22-91 frauds**, so fold-to-fold spread is large (for example AUPRC from 0.69 to 0.83 for XGBoost). Report SDs and be careful with claims.
3. **Dataset C shows the drift.** Fold 2's test block contains the drift onset: recall falls from 0.74-0.76 (fold 1) to 0.41-0.42. In folds 3 and 4 the false-alert rate reaches 5-8%, against the 0.5% target used later. Fold 3 is calibrated on the block that contains the drift onset, but fold 4 is calibrated on a fully post-drift block and still reaches 5.3-5.5%, so most of this comes from the cost rule itself (an alert costs 5 while a missed fraud costs its amount), not only from drift. Cost-optimal thresholds have no false-alert guarantee, which is what Conformal Risk Control addresses (Stage 3).
4. **Budget.** On Dataset C the cost-optimal baselines raise about 11 times the allowed alerts (budget adherence 10.9-11.4), because with these costs alerting is cheap. They do not respect an analyst budget.
5. **LightGBM is weaker than XGBoost on Dataset A** (AUPRC 0.44 against 0.78): with the fixed settings it gives very high scores to about 0.2% of legitimate test rows (51 rows on fold 1, against 6 for XGBoost), which matters when the test window has 28,000 legitimate rows and recall is measured at 0.1% FPR. Not tuned, per the methodology; both are reported as they are. On Dataset C the two models are equal.

## Deviations and caveats (details in docs/deviations.md)
- LightGBM uses reg_lambda = 1.0. With the library default of 0 it diverged (AUPRC on its own training data 0.06). Decided on the training window only. To be confirmed with the supervisor.
- Seed 0 only: both baselines are deterministic at these settings (seeds 0-2 gave identical scores).
- Training time and latency are provisional (single run, n_jobs = 1, 2-core workspace). Final timing in Stage 6.
- Dataset C features are the Handbook's customer-spending and terminal-risk windows, computed from past data only (truncation test and 900 brute-force window checks passed). Terminal risk uses labels at least 7 days old.
