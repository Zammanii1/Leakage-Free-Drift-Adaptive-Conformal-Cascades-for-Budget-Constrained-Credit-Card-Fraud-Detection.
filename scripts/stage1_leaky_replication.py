"""Stage 1: replicate the data pipeline of Gamal et al. (2026) and run the leakage check on it.

Pipeline as described in their Fig. 4 and text (all LEAKY by construction):
  1. drop exact duplicate rows
  2. standardise Time and Amount (StandardScaler on the whole dataset)  -> 30 features
  3. SMOTE (imbalanced-learn defaults) applied to the WHOLE dataset, before any split
  4. random 80:20 train/test split
Their SMOTE seed, split seed and stratification are not reported, so both a stratified
split (methodology) and an unstratified split are run for seeds 0-4.

Outputs (all labelled LEAKY, kept in results/leaky/):
  results/leaky/gamal_pipeline_counts.csv      class counts of every run, vs the paper's 56,461 / 56,841
  results/leaky/leakage_check_leaky.csv        four-condition check for every run
  results/leaky/synthetic_distance_check.csv   how close synthetic test frauds are to training frauds
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_settings  # noqa: E402
from src.splits.leakage import leakage_check  # noqa: E402

PAPER_TEST_LEGIT, PAPER_TEST_FRAUD = 56461, 56841
OUT = ROOT / "results" / "leaky"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    cfg = load_settings()
    seeds = cfg["seeds"]["leaky"]
    raw = pd.read_csv(ROOT / cfg["datasets"]["A"]["file"])
    n_raw = len(raw)
    df = raw.drop_duplicates().reset_index(drop=True)
    orig_rate = float(raw["Class"].mean())  # original dataset fraud rate (before dedup), as in the methodology
    print(f"raw rows {n_raw:,} -> after dedup {len(df):,}; frauds {int(df.Class.sum())}")

    df["normTime"] = StandardScaler().fit_transform(df[["Time"]])
    df["normAmount"] = StandardScaler().fit_transform(df[["Amount"]])
    feats = [f"V{i}" for i in range(1, 29)] + ["normAmount", "normTime"]
    X = df[feats].to_numpy()
    y = df["Class"].to_numpy()
    t_scaled = df["normTime"].to_numpy()
    n_orig = len(df)

    counts, checks, dist_rows = [], [], []
    for seed in seeds:
        Xr, yr = SMOTE(random_state=seed).fit_resample(X, y)
        # imblearn appends the synthetic rows after the originals; verify, never assume
        assert np.allclose(Xr[:n_orig], X) and np.array_equal(yr[:n_orig], y), "unexpected SMOTE row order"
        is_syn = np.arange(len(Xr)) >= n_orig
        time_r = np.concatenate([t_scaled, Xr[n_orig:, feats.index("normTime")]])
        idx = np.arange(len(Xr))
        for strat in (True, False):
            tr, te = train_test_split(idx, test_size=0.2, random_state=seed, stratify=yr if strat else None)
            n_te_f = int(yr[te].sum()); n_te_l = len(te) - n_te_f
            syn_f = int((is_syn[te] & (yr[te] == 1)).sum())
            counts.append({"seed": seed, "stratified": strat, "balanced_rows": len(Xr), "test_rows": len(te),
                           "test_legit": n_te_l, "test_fraud": n_te_f,
                           "test_fraud_synthetic": syn_f, "test_fraud_real": n_te_f - syn_f,
                           "synthetic_share_of_test_fraud_pct": round(100 * syn_f / n_te_f, 3),
                           "paper_test_legit": PAPER_TEST_LEGIT, "paper_test_fraud": PAPER_TEST_FRAUD})
            res = leakage_check(train_ids=tr, test_ids=te, time=time_r, y=yr, original_fraud_rate=orig_rate,
                                is_synthetic=is_syn, ratio_bounds=tuple([0.2, 5.0]))
            checks.append({"seed": seed, "stratified": strat, **res})
        print(f"seed {seed}: balanced {len(Xr):,}; test rows {len(te):,}", flush=True)

        if seed == seeds[0]:  # distance evidence, one seed, stratified split
            tr, te = train_test_split(idx, test_size=0.2, random_state=seed, stratify=yr)
            tr_f = tr[yr[tr] == 1]
            nn = NearestNeighbors(n_neighbors=1).fit(Xr[tr_f])
            rng = np.random.default_rng(0)
            te_f = te[yr[te] == 1]
            for label, sel in (("synthetic test frauds", te_f[is_syn[te_f]]), ("real test frauds", te_f[~is_syn[te_f]])):
                q = sel if len(sel) <= 3000 else rng.choice(sel, 3000, replace=False)
                d, _ = nn.kneighbors(Xr[q])
                dist_rows.append({"group": label, "n_queried": len(q), "median_dist_to_nearest_train_fraud": float(np.median(d)),
                                  "p90_dist": float(np.percentile(d, 90))})
            # reference: distance between real frauds themselves (all original frauds vs others)
            real_f = np.where(y == 1)[0]
            nn2 = NearestNeighbors(n_neighbors=2).fit(X[real_f])
            d2, _ = nn2.kneighbors(X[real_f])
            dist_rows.append({"group": "real frauds to nearest OTHER real fraud (reference)", "n_queried": len(real_f),
                              "median_dist_to_nearest_train_fraud": float(np.median(d2[:, 1])),
                              "p90_dist": float(np.percentile(d2[:, 1], 90))})

    pd.DataFrame(counts).to_csv(OUT / "gamal_pipeline_counts.csv", index=False)
    pd.DataFrame(checks).to_csv(OUT / "leakage_check_leaky.csv", index=False)
    pd.DataFrame(dist_rows).to_csv(OUT / "synthetic_distance_check.csv", index=False)
    print(pd.DataFrame(counts).to_string(index=False))
    print(pd.DataFrame(checks)[["seed", "stratified", "a_no_overlap", "b_no_synthetic_in_test", "c_time_order",
                                "d_fraud_rate_ok", "synthetic_in_test", "test_to_original_rate_ratio", "leakage_free"]].to_string(index=False))
    print(pd.DataFrame(dist_rows).to_string(index=False))


if __name__ == "__main__":
    main()
