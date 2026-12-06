# Running the Gamal et al. (2026) models on a GPU machine

Model 1 (Extra Trees + CNN + LSTM) and Model 2 (Extra Trees + AdaBoost(RF) + AdaBoost(ET)), both with an XGBoost meta-learner,
re-implemented from Tables 5 and 6 of their paper (their code was not available). On the 2-core CPU used for the rest of the project,
Model 1 would take about 12 h for Dataset A alone and over 40 h for ONE fold of Dataset B, so these runs are done on your GPU.
The methodology allows a GPU for the CNN and LSTM of Model 1; the script records which device was used in every result file.
Extra Trees and AdaBoost always run on the CPU, so Model 2 (and the tree part of Model 1) is not sped up by the GPU.

## 1. Set up (Google Colab with a GPU runtime, or your own machine with a CUDA GPU)
    pip install tensorflow xgboost lightgbm imbalanced-learn pyyaml scikit-learn pandas numpy scipy
Unzip the project zip, `cd` into the folder, and create `data/raw/` with:
- Dataset A: `creditcard.csv` (the same file you sent me; SHA-256 in settings.yaml)
- Dataset B: `train_transaction.csv` and `train_identity.csv`
- Dataset C: run `python scripts/generate_dataset_c.py` (fixed seed; the file hash is checked against settings.yaml)

## 2. Run (the script skips finished runs, so you can stop and restart)
Order by cost, cheapest first. Send me `results/gamal/` after each step so I can check it before you spend time on the next.

    # leakage-free, 5 folds, one seed per fold (methodology)
    python scripts/stage6_gamal_run.py A --protocol leakage_free
    python scripts/stage6_gamal_run.py C --protocol leakage_free
    python scripts/stage6_gamal_run.py B --protocol leakage_free

    # LEAKY protocol (SMOTE then random 80:20 split). Start with seed 0; add seeds 1-4 if time allows
    python scripts/stage6_gamal_run.py A --protocol leaky --seeds 0
    python scripts/stage6_gamal_run.py C --protocol leaky --seeds 0
    python scripts/stage6_gamal_run.py B --protocol leaky --seeds 0

Dataset B needs a lot of RAM (the table has 434 columns; the leaky version has 1.1 million rows). Use a machine with at least 16 GB.
Only if one fold of Model 1 on Dataset B takes more than 24 hours, add `--b_recent_fraction 0.5` (methodology rule, must be reported as a deviation).
To run one model: `--models gamal_m1` or `--models gamal_m2`. To run some folds: `--folds 1 2`.

## 3. What to send back
The whole `results/gamal/` folder (small .npz files) and any error text. I compute every metric from those score files.
