# Stage 1 report: leakage in the Gamal et al. (2026) pipeline

Pipeline replicated from the paper text (their code link is not in the PDF): drop duplicates, standardise Time and Amount, SMOTE on the whole dataset, random 80:20 split. Dataset A (ULB), 5 seeds, stratified and unstratified.

## 1. Their test-set counts are reproduced exactly
| | Legitimate | Fraud | Total |
|---|---|---|---|
| Paper (error analysis) | 56,461 | 56,841 | 113,302 |
| This replication, SMOTE then random unstratified 80:20 split, random_state=0 | 56,461 | 56,841 | 113,302 |

The original data hold only 473 unique frauds (492 before removing duplicates). Of the 56,841 test "frauds", 56,741 (99.82%) are synthetic SMOTE rows; 100 are real.
Over the 5 seeds, 99.80%-99.85% of test frauds are synthetic.

## 2. Four-condition leakage check (all 10 runs)
(a) no shared rows: pass (the split is row-disjoint); (b) no synthetic rows in test: FAIL (about 56,500 per run); (c) time order: FAIL (random split); (d) test fraud rate within [0.2, 5.0] x original: FAIL (about 290 x). Leakage-free: 0 of 10 runs.

## 3. Why the synthetic rows leak
Median distance from a synthetic test fraud to the nearest training fraud: 0.0099. Median distance between the 473 real frauds and their nearest other real fraud: 3.54. Synthetic test frauds lie about 350 times closer to training frauds than real frauds lie to each other, because SMOTE interpolates between frauds that are mostly in training. Even the 88 real test frauds are 0.0044 from a training fraud (synthetic copies placed next to them).

## 4. The leakage-free folds pass
All 10 forward-chaining folds (5 for Dataset A, 5 for Dataset C) pass all four conditions (results/leakage_free/leakage_check_folds.csv).

## Caveats
- Their SMOTE seed is unknown; it does not change the counts, which depend only on labels and the split seed.
- Model scores of the replication are not yet run (Stage 6). Their reported 1.0 results are not reproduced here, only the data-pipeline leakage.
