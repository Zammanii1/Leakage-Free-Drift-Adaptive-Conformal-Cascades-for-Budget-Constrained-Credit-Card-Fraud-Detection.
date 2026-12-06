"""Stage 3 feasibility check: CRC alert threshold on the baseline scores (calibration window only).

For every dataset, fold and baseline model: tau2 = crc_tau2(calibration legitimate scores, alpha); alert when score >= tau2 on
the test window. Compare the test false-alert rate with alpha. Decision rule from the methodology: if the false-alert rate
exceeds alpha by more than 50% on more than two of the five folds of any dataset, STOP and report before building the cascade.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import matthews_corrcoef

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_settings  # noqa: E402
from src.conformal.crc import crc_tau2  # noqa: E402
from src.metrics.metrics import cost, savings  # noqa: E402

cfg = load_settings()
alpha = cfg["design"]["alpha"]["main"]
c_alert = cfg["design"]["cost_alert"]["main"]
b = cfg["design"]["budget_per_1000"]["main"]
rows = []
for ds in ("A", "C", "B"):
    for model in ("lightgbm", "xgboost"):
        for fold in range(1, 6):
            z = np.load(ROOT / f"results/leakage_free/scores/{ds}_{model}_f{fold}_s0.npz")
            yc, sc, yt, st, at = z["y_cal"], z["s_cal"], z["y_test"], z["s_test"], z["amt_test"]
            tau2 = crc_tau2(sc[yc == 0], alpha)
            cal_far = float(np.mean(sc[yc == 0] >= tau2))            # check (c)
            alert = st >= tau2
            leg = yt == 0
            far = float(alert[leg].mean())
            tp = int((alert & (yt == 1)).sum())
            n_leg_cal, n_leg_test = int((yc == 0).sum()), int(leg.sum())
            rows.append({"dataset": ds, "model": model, "fold": fold, "alpha": alpha, "tau2": tau2,
                         "n_cal_legit": n_leg_cal, "n_test_legit": n_leg_test, "n_test_fraud": int((yt == 1).sum()),
                         "cal_false_alert_rate": cal_far, "test_false_alert_rate": far, "far_over_alpha": far / alpha,
                         "binomial_sd_of_far": float(np.sqrt(alpha * (1 - alpha) / n_leg_test)),
                         "exceeds_alpha_by_more_than_50pct": bool(far > 1.5 * alpha),
                         "recall": tp / max(1, int((yt == 1).sum())), "precision": tp / max(1, int(alert.sum())),
                         "mcc": float(matthews_corrcoef(yt, alert.astype(int))) if alert.any() else 0.0,
                         "alerts_per_1000": 1000 * alert.mean(), "budget_adherence": alert.sum() / (b * len(yt) / 1000),
                         "savings": savings(yt, at, alert, c_alert)})
out = pd.DataFrame(rows)
out.to_csv(ROOT / "results/leakage_free/stage3_crc_feasibility.csv", index=False)
pd.set_option("display.width", 250)
print(out[["dataset", "model", "fold", "tau2", "cal_false_alert_rate", "test_false_alert_rate", "far_over_alpha",
           "exceeds_alpha_by_more_than_50pct", "recall", "precision", "alerts_per_1000", "budget_adherence"]].round(4).to_string(index=False))
print()
for ds in ("A", "C", "B"):
    for model in ("lightgbm", "xgboost"):
        s = out[(out.dataset == ds) & (out.model == model)]
        n_bad = int(s.exceeds_alpha_by_more_than_50pct.sum())
        print(f"Dataset {ds} {model:8s}: folds with false-alert rate > 1.5 x alpha = {n_bad} of 5 -> "
              f"{'STOP (more than two folds)' if n_bad > 2 else 'continue'}; mean false-alert rate {s.test_false_alert_rate.mean():.4f}")
