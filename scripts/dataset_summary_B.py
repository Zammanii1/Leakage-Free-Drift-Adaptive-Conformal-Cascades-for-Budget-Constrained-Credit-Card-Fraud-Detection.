"""Dataset B summary computed in chunks (the full joined frame does not fit in memory next to other jobs).
Same outputs as dataset_summary.py: reports/dataset_summary_B.csv, reports/blocks_B.csv. Uses the same block rule."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.config import load_settings
from src.splits.blocks import block_edges, block_ids
cfg = load_settings(); d = cfg["datasets"]["B"]
tr_path, id_path = ROOT / d["files"][0], ROOT / d["files"][1]
parts, miss = [], 0
for ch in pd.read_csv(tr_path, chunksize=100_000):
    miss += int(ch.isna().sum().sum()); parts.append(ch[["TransactionID", "isFraud", "TransactionDT"]])
core = pd.concat(parts, ignore_index=True)
idn = pd.read_csv(id_path)
n_id_cols = idn.shape[1] - 1
matched = core.TransactionID.isin(idn.TransactionID)
miss += int(idn.isna().sum().sum()) - 0                     # identity cells that exist
miss += int((~matched).sum()) * n_id_cols                    # identity cells that are missing after the left join
dup_ids = int(core.TransactionID.duplicated().sum()) + int(idn.TransactionID.duplicated().sum())
order = np.argsort(core.TransactionDT.to_numpy(), kind="mergesort")
core = core.iloc[order].reset_index(drop=True)
t = core.TransactionDT.to_numpy(); y = core.isFraud.to_numpy()
edges = block_edges(t, cfg["protocol"]["n_blocks"]); core["block"] = block_ids(len(core), edges)
n_cols = len(pd.read_csv(tr_path, nrows=1).columns) + n_id_cols
summary = {"dataset": "B", "name": d["name"], "rows": len(core), "frauds": int(y.sum()), "fraud_rate_pct": round(100 * y.mean(), 4),
           "time_start": t.min(), "time_end": t.max(), "missing_cells": miss, "exact_duplicate_rows": dup_ids,
           "n_columns": n_cols, "note": "exact duplicates: TransactionID is unique so no full row can repeat; value shown = duplicated TransactionIDs"}
pd.Series(summary).to_frame("value").to_csv(ROOT / "reports" / "dataset_summary_B.csv")
rows = []
for b in range(1, len(edges)):
    s = core[core.block == b]
    rows.append({"block": f"B{b}", "first_row": int(edges[b - 1]), "last_row": int(edges[b]) - 1, "n_rows": len(s), "frauds": int(s.isFraud.sum()),
                 "fraud_rate_pct": round(100 * s.isFraud.mean(), 4), "time_from": s.TransactionDT.min(), "time_to": s.TransactionDT.max()})
blocks = pd.DataFrame(rows); blocks.to_csv(ROOT / "reports" / "blocks_B.csv", index=False)
print(pd.Series(summary).to_string()); print(blocks.to_string(index=False))
