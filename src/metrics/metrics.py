"""Evaluation metrics from the methodology (Section on metrics). y: 0/1 labels, s: fraud scores, amount: transaction amounts."""
import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, matthews_corrcoef, roc_auc_score,
                             roc_curve)


def recall_at_fpr(y, s, max_fpr=0.001):
    fpr, tpr, _ = roc_curve(y, s)
    ok = fpr <= max_fpr
    return float(tpr[ok].max()) if ok.any() else 0.0


def cost(y, amount, alert, c_alert):
    """Misclassification cost = sum of amounts of missed frauds + c_alert x number of alerts."""
    missed = (y == 1) & (~alert)
    return float(amount[missed].sum() + c_alert * alert.sum())


def savings(y, amount, alert, c_alert):
    """1 - cost of model / cost with no model, where cost with no model = sum of amounts of all frauds."""
    base = float(amount[y == 1].sum())
    return float(1.0 - cost(y, amount, alert, c_alert) / base) if base > 0 else float("nan")


def precision_at_k(y, s, k):
    k = int(max(1, min(k, len(y))))
    top = np.argpartition(-s, k - 1)[:k]
    return float(y[top].mean())


def ece(y, p, bins=10):
    """Expected calibration error, equal-width bins."""
    idx = np.minimum((p * bins).astype(int), bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def false_alert_rate(y, alert):
    leg = y == 0
    return float(alert[leg].mean()) if leg.any() else float("nan")


def evaluate(y, s, amount, alert, c_alert, b_per_1000):
    """All baseline metrics at a given alert decision."""
    k = b_per_1000 * len(y) / 1000.0
    tp = int(((y == 1) & alert).sum())
    return {
        "auprc": float(average_precision_score(y, s)),
        "auroc": float(roc_auc_score(y, s)),
        "mcc": float(matthews_corrcoef(y, alert.astype(int))),
        "recall": float(tp / max(1, int((y == 1).sum()))),
        "precision": float(tp / max(1, int(alert.sum()))),
        "false_alert_rate": false_alert_rate(y, alert),
        "recall_at_0.1pct_fpr": recall_at_fpr(y, s, 0.001),
        "precision_at_k": precision_at_k(y, s, k),
        "cost": cost(y, amount, alert, c_alert),
        "savings": savings(y, amount, alert, c_alert),
        "n_alerts": int(alert.sum()),
        "budget_adherence": float(alert.sum() / k),
        "brier": float(brier_score_loss(y, s)),
        "ece": ece(y, s),
        "n_test": int(len(y)), "n_test_fraud": int((y == 1).sum()),
    }
