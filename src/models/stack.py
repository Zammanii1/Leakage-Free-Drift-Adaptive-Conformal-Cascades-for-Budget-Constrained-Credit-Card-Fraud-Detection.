"""Stage 2 of the cascade: time-ordered stacking ensemble (methodology Objective 2, items 7 and 8).

Base learners (fixed hyperparameters from settings.yaml): Extra Trees, LightGBM, XGBoost, MLP.
Meta-learner: logistic regression on the four base-learner fraud probabilities.

Training without leakage (no K-fold, which would mix past and future):
  1. split the training window by time: first 70% = inner-train, last 30% = inner-meta;
  2. fit the base learners on inner-train and predict inner-meta;
  3. fit the meta-learner on those predictions;
  4. refit the base learners on the WHOLE training window.
At scoring time the refitted base learners feed the meta-learner.

LightGBM and XGBoost have no random component at the fixed settings (checked in scripts/stage4_cascade.py), so their
fits can be shared between seeds through `cache`; their fit times are still added to the reported training time.
"""
import time

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

BASE = ["extra_trees", "lightgbm", "xgboost", "mlp"]
DETERMINISTIC = ("lightgbm", "xgboost")


def _spw(y):
    nf = int((y == 1).sum())
    return float((len(y) - nf) / max(1, nf))


def make_base(name, seed, y_fit, cfg):
    p = cfg["models"]["stage2_stack"]["base_learners"]
    if name == "extra_trees":
        return ExtraTreesClassifier(n_estimators=p["extra_trees"]["n_estimators"],
                                    class_weight=p["extra_trees"]["class_weight"], random_state=seed, n_jobs=1)
    if name == "lightgbm":
        q = p["lightgbm"]
        return LGBMClassifier(num_leaves=q["num_leaves"], n_estimators=q["n_estimators"], learning_rate=q["learning_rate"],
                              reg_lambda=q.get("reg_lambda", 0.0), scale_pos_weight=_spw(y_fit), random_state=seed,
                              n_jobs=1, verbose=-1)
    if name == "xgboost":
        q = p["xgboost"]
        return XGBClassifier(max_depth=q["max_depth"], n_estimators=q["n_estimators"], learning_rate=q["learning_rate"],
                             tree_method=q["tree_method"], scale_pos_weight=_spw(y_fit), random_state=seed, n_jobs=1)
    if name == "mlp":
        # early stopping validation is taken from the training data only (sklearn's internal 10% hold-out)
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             MLPClassifier(hidden_layer_sizes=tuple(p["mlp"]["hidden_layer_sizes"]), early_stopping=True,
                                           random_state=seed, max_iter=200))
    raise ValueError(name)


class TimeOrderedStack:
    def __init__(self, cfg, seed):
        self.cfg, self.seed = cfg, seed
        self.fit_time = {}

    def fit(self, X, y, cache=None):
        """X, y: the training window in time order."""
        k = int(0.7 * len(X))
        Xa, ya, Xb, yb = X[:k], y[:k], X[k:], y[k:]
        assert ya.sum() > 0 and yb.sum() > 0, "inner split needs frauds in both parts"
        inner_preds, self.full = {}, {}
        self.fit_time = {}
        # Fit order only affects peak memory (the biggest model, Extra Trees, goes last); every learner has its own
        # random_state, so results are identical to fitting in BASE order. Meta-learner columns stay in BASE order.
        for name in ("mlp", "xgboost", "lightgbm", "extra_trees"):
            key = (name,)
            if cache is not None and name in DETERMINISTIC and key in cache:
                inner_p, full, t_inner, t_full = cache[key]
            else:
                t0 = time.perf_counter()
                inner = make_base(name, self.seed, ya, self.cfg).fit(Xa, ya)
                t_inner = time.perf_counter() - t0
                inner_p = inner.predict_proba(Xb)[:, 1]
                del inner
                t0 = time.perf_counter()
                full = make_base(name, self.seed, y, self.cfg).fit(X, y)
                t_full = time.perf_counter() - t0
                if cache is not None and name in DETERMINISTIC:
                    cache[key] = (inner_p, full, t_inner, t_full)
            inner_preds[name] = inner_p
            self.full[name] = full
            self.fit_time[name] = t_inner + t_full
        meta_X = [inner_preds[n] for n in BASE]
        t0 = time.perf_counter()
        self.meta = LogisticRegression(max_iter=1000).fit(np.column_stack(meta_X), yb)
        self.fit_time["meta"] = time.perf_counter() - t0
        self.train_time = float(sum(self.fit_time.values()))
        return self

    def base_proba(self, X):
        return np.column_stack([self.full[n].predict_proba(X)[:, 1] for n in BASE])

    def predict_proba(self, X):
        return self.meta.predict_proba(self.base_proba(X))[:, 1]
