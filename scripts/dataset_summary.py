"""Dataset summary table (Stage 0 output): size, frauds, fraud rate, time span, block boundaries.

Usage:  python scripts/dataset_summary.py C        (or A, B once the raw files are in data/raw/)
Writes: reports/dataset_summary_<X>.csv and reports/blocks_<X>.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_settings  # noqa: E402
from src.splits.blocks import sort_by_time, block_edges, block_ids  # noqa: E402


def load_raw(key, cfg):
    d = cfg["datasets"][key]
    if key == "A":
        return pd.read_csv(ROOT / d["file"])
    if key == "B":
        tr = pd.read_csv(ROOT / d["files"][0])
        idn = pd.read_csv(ROOT / d["files"][1])
        for f in (tr, idn):                                   # float32 to fit in 7 GB of RAM; counts are unaffected
            for c in f.select_dtypes("float64").columns:
                f[c] = f[c].astype("float32")
        return tr.merge(idn, on="TransactionID", how="left")
    if key == "C":
        return pd.read_csv(ROOT / d["file"], parse_dates=["TX_DATETIME"])
    raise ValueError(key)


def main(key):
    cfg = load_settings()
    d = cfg["datasets"][key]
    df = load_raw(key, cfg)
    n_raw = len(df)
    df = sort_by_time(df, d["time_col"])
    t = df[d["time_col"]]
    edges = block_edges(t.to_numpy(), cfg["protocol"]["n_blocks"])
    df["block"] = block_ids(len(df), edges)

    y = df[d["target"]]
    dup_rows = int(df.drop(columns=["orig_row", "block"]).duplicated().sum())
    summary = {
        "dataset": key, "name": d["name"], "rows": n_raw, "frauds": int(y.sum()),
        "fraud_rate_pct": round(100 * y.mean(), 4),
        "time_start": t.min(), "time_end": t.max(),
        "missing_cells": int(df.isna().sum().sum()), "exact_duplicate_rows": dup_rows,
        "n_columns": df.shape[1] - 2,
    }
    pd.Series(summary).to_frame("value").to_csv(ROOT / "reports" / f"dataset_summary_{key}.csv")

    rows = []
    for b in range(1, len(edges)):
        s = df[df.block == b]
        rows.append({"block": f"B{b}", "first_row": int(edges[b - 1]), "last_row": int(edges[b]) - 1,
                     "n_rows": len(s), "frauds": int(s[d["target"]].sum()),
                     "fraud_rate_pct": round(100 * s[d["target"]].mean(), 4),
                     "time_from": s[d["time_col"]].min(), "time_to": s[d["time_col"]].max()})
    blocks = pd.DataFrame(rows)
    blocks.to_csv(ROOT / "reports" / f"blocks_{key}.csv", index=False)
    print(pd.Series(summary).to_string())
    print(blocks.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
