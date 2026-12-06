"""Stage 4 summary: ablations A1-A4 per dataset, mean +/- SD across folds (seeds averaged within each fold first)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "leakage_free"
M = ["auprc", "mcc", "recall", "false_alert_rate", "far_over_alpha", "savings", "recall_at_0.1pct_fpr", "precision_at_k",
     "budget_adherence", "escalation_rate", "stage1_miss_rate_test", "coverage", "mean_set_size", "share_two_label_sets",
     "latency_ms_median", "throughput_tx_per_s", "stage1_train_s", "stage2_train_s"]


def main():
    frames = [pd.read_csv(RES / f"cascade_{k}.csv") for k in ("A", "C", "B") if (RES / f"cascade_{k}.csv").exists()]
    d = pd.concat(frames, ignore_index=True)
    main_rows = d[d.sensitivity.isna() | (d.sensitivity == "")]
    main_rows.to_csv(RES / "stage4_cascade_per_run.csv", index=False)
    per_fold = main_rows.groupby(["dataset", "variant", "fold"])[M].mean().reset_index()   # seeds averaged
    per_fold.round(4).to_csv(RES / "stage4_cascade_per_fold.csv", index=False)
    g = per_fold.groupby(["dataset", "variant"])[M]
    mean, sd = g.mean(), g.std(ddof=1)
    table = pd.DataFrame(index=mean.index)
    for m in M:
        table[m] = [f"{a:.3f} +/- {b:.3f}" if np.isfinite(b) else f"{a:.3f}" for a, b in zip(mean[m], sd[m])]
    table["folds_FAR_over_1.5alpha"] = per_fold.assign(x=per_fold.far_over_alpha > 1.5).groupby(["dataset", "variant"]).x.sum()
    table.to_csv(RES / "stage4_cascade_mean_sd.csv")
    sens = d[d.sensitivity.notna() & (d.sensitivity != "")]
    sens.to_csv(RES / "stage4_sensitivity_fold5.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(table[["auprc", "mcc", "recall", "false_alert_rate", "far_over_alpha", "folds_FAR_over_1.5alpha", "savings", "escalation_rate", "coverage"]].to_string())
    print(table[["latency_ms_median", "throughput_tx_per_s", "stage1_train_s", "stage2_train_s", "mean_set_size", "share_two_label_sets"]].to_string())
    print("\nSensitivity (A4, fold 5, seed 0):")
    print(sens[["dataset", "sensitivity", "tau1", "tau2", "false_alert_rate", "recall", "precision", "savings", "budget_adherence", "coverage", "escalation_rate"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
