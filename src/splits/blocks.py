"""Time-ordered blocks and forward-chaining folds (methodology Objective 2).

Rules fixed in settings.yaml:
  * rows are sorted by time (stable sort, never shuffled);
  * the sorted data are cut into 10 consecutive blocks of (nearly) equal size;
  * a boundary is moved forward to the next change of timestamp so that a group
    of identical timestamps is never split between two blocks. This guarantees
    the strict ordering "latest training time < earliest test time" required by
    the leakage check, even for ULB whose Time column has whole seconds.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


def sort_by_time(df: pd.DataFrame, time_col: str) -> pd.DataFrame:
    """Stable sort by time. Original row order is kept inside equal timestamps."""
    out = df.sort_values(time_col, kind="mergesort")
    out = out.assign(orig_row=out.index.to_numpy())  # position in the raw file, used by the leakage check
    return out.reset_index(drop=True)


def block_edges(time_values, n_blocks: int = 10) -> np.ndarray:
    """Row positions [e0=0, e1, ..., e_n=len] of the block boundaries (time must be sorted)."""
    t = np.asarray(time_values)
    if np.any(np.diff(t.astype("int64") if np.issubdtype(t.dtype, np.datetime64) else t) < 0):
        raise ValueError("time values must be sorted ascending")
    n = len(t)
    edges = [0]
    for k in range(1, n_blocks):
        pos = int(round(k * n / n_blocks))
        pos = max(pos, edges[-1] + 1)
        while pos < n and t[pos] == t[pos - 1]:  # do not split identical timestamps
            pos += 1
        edges.append(min(pos, n))
    edges.append(n)
    return np.array(edges, dtype=int)


def block_ids(n_rows: int, edges: np.ndarray) -> np.ndarray:
    """Block number 1..n_blocks for every row."""
    ids = np.empty(n_rows, dtype=int)
    for b in range(len(edges) - 1):
        ids[edges[b]:edges[b + 1]] = b + 1
    return ids


@dataclass
class Fold:
    fold: int
    train_idx: np.ndarray
    cal_idx: np.ndarray
    test_idx: np.ndarray
    train_blocks: tuple
    cal_block: int
    test_block: int


def forward_chaining_folds(edges: np.ndarray, fold_specs: list) -> list:
    """Build the five forward-chaining folds from settings.yaml (protocol.folds)."""
    folds = []
    for s in fold_specs:
        tr_lo, tr_hi = s["train"]
        train_idx = np.arange(edges[tr_lo - 1], edges[tr_hi])
        cal_idx = np.arange(edges[s["calibration"] - 1], edges[s["calibration"]])
        test_idx = np.arange(edges[s["test"] - 1], edges[s["test"]])
        folds.append(Fold(s["fold"], train_idx, cal_idx, test_idx, (tr_lo, tr_hi), s["calibration"], s["test"]))
    return folds
