"""Stage 1: the leakage-free forward-chaining folds must pass the same four-condition check.

Writes results/leakage_free/leakage_check_folds.csv for Datasets A and C (B once its files are added).
No resampling is used, so no synthetic rows exist; this run checks overlap, time order and fraud rate.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_settings  # noqa: E402
from src.splits.blocks import sort_by_time, block_edges, forward_chaining_folds  # noqa: E402
from src.splits.leakage import leakage_check  # noqa: E402

TIME = {"A": "Time", "C": "TX_TIME_SECONDS"}  # numeric time used for the strict-order check
TARGET = {"A": "Class", "C": "TX_FRAUD"}


def main(keys):
    cfg = load_settings()
    rows = []
    for key in keys:
        d = cfg["datasets"][key]
        df = pd.read_csv(ROOT / d["file"])
        orig_rate = float(df[TARGET[key]].mean())
        df = sort_by_time(df, TIME[key])
        t = df[TIME[key]].to_numpy()
        y = df[TARGET[key]].to_numpy()
        edges = block_edges(t, cfg["protocol"]["n_blocks"])
        for f in forward_chaining_folds(edges, cfg["protocol"]["folds"]):
            res = leakage_check(train_ids=f.train_idx, cal_ids=f.cal_idx, test_ids=f.test_idx, time=t, y=y,
                                original_fraud_rate=orig_rate, is_synthetic=np.zeros(len(df), dtype=bool))
            res.update({"dataset": key, "fold": f.fold, "train_blocks": f"B{f.train_blocks[0]}-B{f.train_blocks[1]}",
                        "cal_block": f"B{f.cal_block}", "test_block": f"B{f.test_block}",
                        "n_cal_frauds": int(y[f.cal_idx].sum()), "n_train_frauds": int(y[f.train_idx].sum())})
            rows.append(res)
    out = pd.DataFrame(rows)
    cols = ["dataset", "fold", "train_blocks", "cal_block", "test_block", "n_train", "n_test", "n_train_frauds",
            "n_cal_frauds", "n_test_fraud", "test_fraud_rate", "test_to_original_rate_ratio", "a_no_overlap",
            "b_no_synthetic_in_test", "c_time_order", "d_fraud_rate_ok", "leakage_free"]
    out[cols].to_csv(ROOT / "results" / "leakage_free" / "leakage_check_folds.csv", index=False)
    print(out[cols].to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:] or ["A", "C"])
