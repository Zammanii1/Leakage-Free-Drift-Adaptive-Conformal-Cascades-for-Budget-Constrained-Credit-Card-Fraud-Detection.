# Stage 3 report: feasibility of the CRC alert threshold (Datasets A and C)

**Question.** Does a Conformal Risk Control threshold, computed on the calibration window only, keep the false-alert rate near alpha = 0.005 on time-ordered test windows?
**Method.** tau2 = smallest score for which [number of calibration legitimate transactions with score >= tau2 + 1] / [number of calibration legitimate transactions + 1] <= alpha. Alert when score >= tau2. Applied to the saved LightGBM (the methodology's baseline) and XGBoost scores of the five leakage-free folds, seed 0.

## Code checks (methodology items a, b, c)
- tau1 and tau2 match a brute-force search on 3,000 random cases each (with ties and weights): 0 mismatches.
- Re-applied to the calibration window, the false-alert rate is at most alpha and the miss rate at most beta in every case; on the real data the calibration false-alert rate is 0.0049-0.0050 in all 20 runs.
- Simulation under exchangeable data: mean test false-alert rate 0.00479 for alpha = 0.005 (and 0.0089 for 0.01, 0.045 for 0.05), i.e. at or below alpha, as the theory says.

## Test false-alert rate against alpha = 0.005 (LightGBM)
| Fold | A: FAR | A: FAR / alpha | C: FAR | C: FAR / alpha |
|---|---|---|---|---|
| 1 | 0.0058 | 1.17 | 0.0054 | 1.09 |
| 2 | 0.0047 | 0.95 | 0.0043 | 0.86 |
| 3 | 0.0042 | 0.84 | **0.0118** | **2.36** |
| 4 | 0.0039 | 0.78 | **0.0083** | **1.66** |
| 5 | 0.0050 | 1.00 | 0.0050 | 1.01 |

XGBoost: Dataset A fold 1 reaches 0.0188 (3.75 x alpha); Dataset C folds 3 and 4 reach 0.0151 and 0.0096 (3.0 and 1.9 x alpha).

## Decision rule (stop if FAR > 1.5 x alpha on MORE THAN TWO of five folds of any dataset)
| Dataset | LightGBM | XGBoost |
|---|---|---|
| A | 0 of 5 folds | 1 of 5 |
| C | 2 of 5 | 2 of 5 |

**Result: the stop rule is not triggered (the limit is more than two), so the full cascade can be built. Dataset C sits exactly at the limit** on both models.

## What the results mean
1. Dataset A: the guarantee holds well. Mean FAR 0.0047 (LightGBM), within sampling noise of alpha (binomial SD about 0.0004 on 28,000 legitimate test rows).
2. Dataset C: the guarantee fails on folds 3 and 4, the folds whose calibration block (B7) contains or follows the drift onset and whose test blocks are fully post-drift. A likely cause (not yet tested) is that legitimate scores shift after the drift, because the terminal-risk and customer-window features change, so calibration and test are no longer exchangeable. This is the expected kind of failure of static CRC under drift, and it is the case for the drift monitor and weighted recalibration of Stage 5. It must be reported honestly in Chapter 4, not hidden.
3. Alert budget: alerts per 1,000 transactions are 5-9 on Dataset A (budget adherence 1.0-1.7 for LightGBM) but 12-42 on Dataset C (adherence 2.4-8.4). On Dataset C the fraud rate of the test blocks is 0.9-4.8% (9-48 frauds per 1,000), so a budget of b = 5 per 1,000 cannot be met by any detector that catches the frauds. alpha = 0.005 bounds false alerts only; the budget statement in the methodology (alpha must not exceed b/1000) assumes a low fraud rate such as Dataset A's 0.17%.
4. Recall at this alpha: 0.67-0.89 on Dataset A; 0.39-0.79 on Dataset C (low on folds 2-4, where the drift hits).

## Decisions needed
- Budget b on Dataset C (see point 3): keep b = 5 and report adherence as a finding, or define the budget for Dataset C relative to its fraud rate. This changes a fixed design parameter, so it needs the supervisor's agreement; nothing has been changed.
