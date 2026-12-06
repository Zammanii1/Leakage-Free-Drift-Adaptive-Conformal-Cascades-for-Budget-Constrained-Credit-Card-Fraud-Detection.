"""LEAKY protocol of Gamal et al. (2026), methodology Test 2. Every result produced from this data is labelled LEAKY.

Steps (all on the FULL dataset, before any split):
  1. standardise the numeric columns (Dataset A: Time and Amount; B and C: all feature columns);
  2. SMOTE (imbalanced-learn defaults, random_state = seed) until the two classes are equal in size;
  3. stratified random 80:20 split of the resampled data (random_state = seed);
  4. the training part is split at random into train_fit (80%) and calibration (20%) for every system that needs a
     calibration window. Rows of train_fit are shuffled so that the stack's inner split is random, not synthetic-last.
Dataset-specific choices (methodology says "standardise the numeric columns"; SMOTE cannot take missing values):
  A  features V1..V28, normAmount, normTime (30), exact duplicate rows dropped as in Gamal et al.
  B  the 419 features of src/data/dataset_b.py, ordinal encoder fitted on the FULL data, NaN -> column median
  C  the Handbook features of src/data/features.py, built on the original time-ordered data
Amount for cost metrics: the Amount feature is inverted to its original scale (synthetic rows carry the interpolated value, clipped at 0).
A time column is carried through SMOTE (interpolated for synthetic rows) only to run the leakage check; it is not a feature.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.data.dataset_b import fit_B, load_B, transform_B
from src.data.features import BUILDERS
from src.splits.blocks import sort_by_time
from src.splits.leakage import leakage_check

ROOT = Path(__file__).resolve().parents[2]


def load_raw_features(key, cfg, max_rows=None):
    """Returns X (float32, unscaled, NaN-free), y, amount (original scale), time, amount_col_index, orig_rate."""
    if key == "A":
        raw = pd.read_csv(ROOT / cfg["datasets"]["A"]["file"])
        orig_rate = float(raw["Class"].mean())
        df = raw.drop_duplicates().reset_index(drop=True)
        feats = [f"V{i}" for i in range(1, 29)] + ["Amount", "Time"]
        X = df[feats].to_numpy(np.float32)
        return X, df["Class"].to_numpy(), df["Amount"].to_numpy(float), df["Time"].to_numpy(float), 28, orig_rate
    if key == "C":
        raw = pd.read_csv(ROOT / cfg["datasets"]["C"]["file"], parse_dates=["TX_DATETIME"])
        orig_rate = float(raw["TX_FRAUD"].mean())
        df = sort_by_time(raw, "TX_TIME_SECONDS")
        F = BUILDERS["C"](df)
        return (F.to_numpy(np.float32), df["TX_FRAUD"].to_numpy(), df["TX_AMOUNT"].to_numpy(float),
                df["TX_TIME_SECONDS"].to_numpy(float), list(F.columns).index("TX_AMOUNT"), orig_rate)
    if key == "B":
        df = load_B(cfg)
        orig_rate = float(df["isFraud"].mean())
        enc = fit_B(df, np.arange(len(df)))                       # encoder fitted on the full data (leaky by design)
        X = transform_B(df, enc)
        med = np.nanmedian(X, axis=0)
        med = np.where(np.isnan(med), 0.0, med)
        r, c = np.where(np.isnan(X))
        X[r, c] = med[c]
        return (X, df["isFraud"].to_numpy(), df["TransactionAmt"].to_numpy(float), df["TransactionDT"].to_numpy(float),
                enc["features"].index("TransactionAmt"), orig_rate)
    raise ValueError(key)


def build_leaky(key, cfg, seed, raw=None, save_check=None):
    """Returns a dict with Xfit, yfit, amt_fit, Xcal, ycal, amt_cal, Xte, yte, amt_te, leakage-check result, class counts."""
    X, y, amount, t, amt_idx, orig_rate = raw if raw is not None else load_raw_features(key, cfg)
    n_orig = len(y)
    sc = StandardScaler().fit(X)
    mean_amt, sd_amt = float(sc.mean_[amt_idx]), float(sc.scale_[amt_idx])
    Z = sc.transform(X).astype(np.float32)
    tz = ((t - t.mean()) / t.std()).astype(np.float32)[:, None]
    Zt = np.hstack([Z, tz])                                        # time rides along for the leakage check only
    Xr, yr = SMOTE(random_state=seed).fit_resample(Zt, y)
    assert np.allclose(Xr[:n_orig], Zt) and np.array_equal(yr[:n_orig], y), "unexpected SMOTE row order"
    is_syn = np.arange(len(Xr)) >= n_orig
    time_r = Xr[:, -1]
    Xr = Xr[:, :-1]
    idx = np.arange(len(Xr))
    tr, te = train_test_split(idx, test_size=0.2, random_state=seed, stratify=yr)
    chk = leakage_check(train_ids=tr, test_ids=te, time=time_r, y=yr, original_fraud_rate=orig_rate, is_synthetic=is_syn,
                        ratio_bounds=tuple([0.2, 5.0]))
    fit, cal = train_test_split(tr, test_size=0.2, random_state=seed, stratify=yr[tr])
    rng = np.random.default_rng(seed)
    fit = rng.permutation(fit)
    amt = lambda ii: np.clip(Xr[ii, amt_idx].astype(float) * sd_amt + mean_amt, 0, None)
    out = {"Xfit": Xr[fit], "yfit": yr[fit], "amt_fit": amt(fit), "Xcal": Xr[cal], "ycal": yr[cal], "amt_cal": amt(cal),
           "Xte": Xr[te], "yte": yr[te], "amt_te": amt(te), "leakage_check": chk,
           "counts": {"dataset": key, "seed": seed, "original_rows": n_orig, "balanced_rows": len(Xr),
                      "train_fit": len(fit), "cal": len(cal), "test": len(te),
                      "test_legit": int((yr[te] == 0).sum()), "test_fraud": int((yr[te] == 1).sum()),
                      "test_fraud_synthetic": int((is_syn[te] & (yr[te] == 1)).sum()),
                      "synthetic_share_of_test_fraud_pct": round(100 * float((is_syn[te] & (yr[te] == 1)).sum() / max(1, (yr[te] == 1).sum())), 3)}}
    return out
