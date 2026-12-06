"""Causality test for the Dataset C features, plus a brute-force check of the window code.

1. Truncation test: features of rows [0, m) computed on the first m rows only must equal the features of
   the same rows computed on the full table. If any feature looked at a later row, they would differ.
2. Brute force: for 300 random rows, recompute every window feature with plain pandas filtering and compare.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.features import build_features_C, C_WINDOWS, C_DELAY  # noqa: E402
from src.splits.blocks import sort_by_time  # noqa: E402


def main():
    df = pd.read_csv(ROOT / "data/raw/simulated_drift.csv", parse_dates=["TX_DATETIME"])
    df = sort_by_time(df, "TX_TIME_SECONDS")
    full = build_features_C(df)

    # 1. truncation test at three cut points
    for frac in (0.3, 0.6, 0.9):
        m = int(len(df) * frac)
        part = build_features_C(df.iloc[:m].reset_index(drop=True))
        same = np.allclose(part.to_numpy(), full.iloc[:m].to_numpy(), equal_nan=True)
        print(f"truncation test, first {m:,} rows: identical = {same}")
        assert same

    # 2. brute force on random rows (day >= 40 so every window is full)
    rng = np.random.default_rng(0)
    cand = np.where(df["TX_TIME_DAYS"].to_numpy() >= 40)[0]
    rows = rng.choice(cand, 300, replace=False)
    t = df["TX_TIME_SECONDS"].to_numpy()
    day = 86400
    bad = 0
    for i in rows:
        r = df.iloc[i]
        past = df.iloc[: i + 1]  # rows up to and including the row itself (position based)
        for w in C_WINDOWS:
            c = past[(past.CUSTOMER_ID == r.CUSTOMER_ID) & (past.TX_TIME_SECONDS > r.TX_TIME_SECONDS - w * day)]
            exp_n, exp_avg = len(c), c.TX_AMOUNT.mean()
            tr = df[(df.TERMINAL_ID == r.TERMINAL_ID) & (df.TX_TIME_SECONDS > r.TX_TIME_SECONDS - (C_DELAY + w) * day)
                    & (df.TX_TIME_SECONDS <= r.TX_TIME_SECONDS - C_DELAY * day)]
            exp_risk = tr.TX_FRAUD.mean() if len(tr) else 0.0
            got = full.iloc[i]
            ok = (got[f"CUSTOMER_ID_NB_TX_{w}DAY_WINDOW"] == exp_n
                  and np.isclose(got[f"CUSTOMER_ID_AVG_AMOUNT_{w}DAY_WINDOW"], exp_avg)
                  and got[f"TERMINAL_ID_NB_TX_{w}DAY_WINDOW"] == len(tr)
                  and np.isclose(got[f"TERMINAL_ID_RISK_{w}DAY_WINDOW"], exp_risk))
            bad += (not ok)
    print(f"brute-force check: {300 * len(C_WINDOWS) - bad} of {300 * len(C_WINDOWS)} (row, window) pairs match")
    assert bad == 0
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
