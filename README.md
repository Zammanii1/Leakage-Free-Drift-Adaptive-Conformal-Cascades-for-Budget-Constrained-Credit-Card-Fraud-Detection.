# Leakage-Free, Drift-Adaptive Conformal Cascades for Credit Card Fraud Detection

Final year project code. Reference study: Gamal, Younis & Makram (2026), Scientific Reports 16, 10944,
https://doi.org/10.1038/s41598-026-42891-4

Status (2026-12-04): Stages 0-5 done on Datasets A and C, Stages 0-4 done on B (Stage 5 on B and Stage 6 onward pending). Run order: see "How to run" below and docs/deviations.md for every departure from the methodology.

## Layout
- `settings.yaml` : every fixed design parameter (single source of truth). Do not edit after results are seen; log changes in `docs/deviations.md`.
- `src/` : modules (`data`, `splits`, `models`, `conformal`, `drift`, `metrics`, `statistics`, `app`).
- `scripts/` : runnable steps.
- `data/raw/` : original files, never modified and never uploaded to GitHub.
- `results/leaky/`, `results/leakage_free/`, `results/drift/` : kept separate on purpose.
- `reports/` : dataset summaries, leakage reports.

## Install
    pip install -r requirements.txt

## Data
- **Dataset A (ULB):** download `creditcard.csv` from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud into `data/raw/`.
- **Dataset B (IEEE-CIS):** join the competition at https://www.kaggle.com/c/ieee-fraud-detection/data, then put `train_transaction.csv` and `train_identity.csv` into `data/raw/`. The competition rules do not allow redistribution, so these files are not in the repository.
- **Dataset C (simulated drift):** regenerate exactly with `python scripts/generate_dataset_c.py` (fixed seeds; SHA-256 recorded in `settings.yaml`).

## Dataset summary and blocks
    python scripts/dataset_summary.py C

## Licence note
`scripts/generate_dataset_c.py` is adapted from the Fraud Detection Handbook simulator (GNU GPL v3), Le Borgne et al. (2022),
https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook

## How to run (from the project folder)
    python scripts/dataset_summary.py A                  # also B, C
    python scripts/stage1_leaky_replication.py           # Stage 1: the paper's leaky pipeline and the leakage check
    python scripts/stage1_leakage_free_folds.py A C      # Stage 1: honest time-ordered folds
    python scripts/stage2_baselines.py A                 # Stage 2: cost-sensitive LightGBM and XGBoost
    python scripts/stage3_feasibility.py                 # Stage 3: static CRC false-alert check
    python scripts/stage4_cascade.py A --seeds 0 1 2     # Stage 4: cascade and ablations A1-A4
    python scripts/stage5_stream.py A --seeds 0 1 2      # Stage 5: drift policies P1-P4
Dataset B needs about 8 GB RAM: prepare one fold (`scripts/prepare_B_fold.py <fold>`), then run `stage4_cascade.py B --seeds 0 --folds <fold>` (see `scripts/run_B_stage4.sh`).
Gamal et al. models (GPU): see `GPU_RUN_GAMAL.md`.
