"""Cost-sensitive LightGBM and XGBoost baselines (hyperparameters fixed in settings.yaml, Stage 2 values)."""
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBClassifier


def scale_pos_weight(y_train):
    n_fraud = int((y_train == 1).sum())
    return float((len(y_train) - n_fraud) / max(1, n_fraud))


def make_model(name, seed, spw, cfg):
    m = cfg["models"]["stage2_stack"]["base_learners"]
    if name == "lightgbm":
        p = m["lightgbm"]
        clf = LGBMClassifier(num_leaves=p["num_leaves"], n_estimators=p["n_estimators"],
                             learning_rate=p["learning_rate"], reg_lambda=p.get("reg_lambda", 0.0),
                             scale_pos_weight=spw, random_state=seed, n_jobs=1, verbose=-1)
    elif name == "xgboost":
        p = m["xgboost"]
        clf = XGBClassifier(max_depth=p["max_depth"], n_estimators=p["n_estimators"],
                            learning_rate=p["learning_rate"], tree_method=p["tree_method"],
                            scale_pos_weight=spw, random_state=seed, n_jobs=1)
    else:
        raise ValueError(name)
    # The pipeline is fitted on the training window only. The Stage 2 datasets (A, C) have no missing values and
    # trees need no scaling, so the preprocessing step is the identity; for Dataset B it will hold the
    # imputation/encoding steps, which must also be fitted on the training window only.
    return Pipeline([("prep", FunctionTransformer(validate=False)), ("model", clf)])


def cost_optimal_threshold(y, s, amount, c_alert):
    """Threshold t (alert if score >= t) minimising cost on the calibration window.

    cost(t) = sum of amounts of frauds with score < t + c_alert x (number of scores >= t).
    Ties in score are handled by only evaluating thresholds at distinct score values.
    Among equal-cost thresholds the highest (fewest alerts) is chosen. "No alerts" is also a candidate.
    """
    order = np.argsort(-s, kind="mergesort")
    s_sorted, y_sorted, a_sorted = s[order], y[order], amount[order]
    fraud_amt = np.where(y_sorted == 1, a_sorted, 0.0)
    total_fraud = fraud_amt.sum()
    # alert the top j rows (j = 1..n): missed = total_fraud - cumulative fraud amount of the top j
    j = np.arange(1, len(s) + 1)
    cost_j = (total_fraud - np.cumsum(fraud_amt)) + c_alert * j
    # only cut points where the next score is different (ties cannot be split)
    valid = np.ones(len(s), dtype=bool)
    valid[:-1] = s_sorted[:-1] != s_sorted[1:]
    cost_valid = np.where(valid, cost_j, np.inf)
    best = int(np.argmin(cost_valid))  # first minimum = highest threshold among equal costs
    if total_fraud <= cost_valid[best]:  # no alerts is at least as cheap
        return float("inf"), float(total_fraud)
    return float(s_sorted[best]), float(cost_valid[best])
