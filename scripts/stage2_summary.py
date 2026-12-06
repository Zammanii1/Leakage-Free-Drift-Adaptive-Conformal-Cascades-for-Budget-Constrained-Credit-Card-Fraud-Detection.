"""Stage 2 summary: baseline results per fold and mean +/- SD across the five folds, plus Stage 3 pre-check numbers."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "leakage_free"
METRICS = ["auprc", "mcc", "recall", "false_alert_rate", "recall_at_0.1pct_fpr", "precision_at_k", "savings",
           "budget_adherence", "latency_ms_median", "train_time_s"]


def main():
    frames = [pd.read_csv(RES / f"baselines_{k}.csv") for k in ("A", "C", "B") if (RES / f"baselines_{k}.csv").exists()]
    d = pd.concat(frames, ignore_index=True)
    per_fold = d[["dataset", "model", "fold", "n_test_fraud", "threshold"] + METRICS].round(4)
    per_fold.to_csv(RES / "stage2_baselines_per_fold.csv", index=False)
    g = d.groupby(["dataset", "model"])[METRICS]
    mean, sd = g.mean(), g.std(ddof=1)
    table = pd.DataFrame(index=mean.index)
    for m in METRICS:
        table[m] = [f"{a:.3f} +/- {b:.3f}" for a, b in zip(mean[m], sd[m])]
    table.to_csv(RES / "stage2_baselines_mean_sd.csv")
    print(per_fold.to_string(index=False))
    print()
    print(table.to_string())


if __name__ == "__main__":
    main()
