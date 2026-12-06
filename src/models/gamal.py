"""Re-implementation of the two stacking models of Gamal, Younis & Makram (2026), Sci Rep 16, 10944, from their Tables 5 and 6.
Their source code could not be obtained, so this is a re-implementation from the tables (stated in the report).

Model 1: StackingClassifier(Extra Trees, CNN, LSTM; final estimator XGBoost; cv default = 5-fold stratified; stack_method auto)
Model 2: StackingClassifier(Extra Trees, AdaBoost(Random Forest), AdaBoost(Extra Trees); final estimator XGBoost; same stacking)
Input to CNN/LSTM: each row reshaped to (n_features, 1) as in their Table 5 (input shape (30, 1) for Dataset A).

Version differences recorded as deviations: scikit-learn >= 1.6 has no AdaBoost algorithm="SAMME.R" (their setting), so the default SAMME
is used; use_label_encoder was removed from XGBoost 2 and is omitted; the Table 5 Extra Trees random_state is None, here set to the seed.
"""
import os
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier, RandomForestClassifier, StackingClassifier
from xgboost import XGBClassifier


class KerasSeqClassifier(ClassifierMixin, BaseEstimator):
    """Scikit-learn wrapper around the CNN or LSTM of their Table 5 (Adam lr 0.001, binary cross-entropy, 20 epochs, batch 32)."""

    def __init__(self, arch="cnn", epochs=20, batch_size=32, random_state=0):
        self.arch, self.epochs, self.batch_size, self.random_state = arch, epochs, batch_size, random_state

    def _build(self, L):
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        from tensorflow.keras import layers, models, optimizers
        if self.arch == "cnn":
            m = models.Sequential([layers.Input((L, 1)), layers.Conv1D(64, 3, activation="relu"), layers.MaxPooling1D(2),
                                   layers.Conv1D(128, 3, activation="relu"), layers.MaxPooling1D(2), layers.Flatten(),
                                   layers.Dense(64, activation="relu"), layers.Dense(1, activation="sigmoid")])
        else:
            m = models.Sequential([layers.Input((L, 1)), layers.LSTM(100, return_sequences=True), layers.LSTM(50),
                                   layers.Dense(64, activation="relu"), layers.Dense(1, activation="sigmoid")])
        m.compile(optimizer=optimizers.Adam(learning_rate=0.001, beta_1=0.9, beta_2=0.999, epsilon=1e-07),
                  loss="binary_crossentropy", metrics=["accuracy"])
        return m

    def fit(self, X, y):
        import tensorflow as tf
        tf.keras.utils.set_random_seed(int(self.random_state))
        X = np.asarray(X, dtype="float32")
        self.classes_ = np.array([0, 1])
        self.model_ = self._build(X.shape[1])
        self.model_.fit(X[:, :, None], np.asarray(y, dtype="float32"), epochs=self.epochs, batch_size=self.batch_size, verbose=0)
        return self

    def predict_proba(self, X):
        p = self.model_.predict(np.asarray(X, dtype="float32")[:, :, None], batch_size=4096, verbose=0).ravel()
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def _meta(seed):
    return XGBClassifier(objective="binary:logistic", eval_metric="logloss", n_estimators=100, max_depth=6, learning_rate=0.3,
                         subsample=1.0, colsample_bytree=1.0, random_state=seed)


def make_gamal(name, seed=0, epochs=20, n_jobs=None):
    if name == "gamal_m1":
        est = [("et", ExtraTreesClassifier(n_estimators=100, criterion="gini", max_depth=None, min_samples_split=2, min_samples_leaf=1,
                                           max_features="sqrt", bootstrap=False, random_state=seed)),
               ("cnn", KerasSeqClassifier("cnn", epochs, 32, seed)), ("lstm", KerasSeqClassifier("lstm", epochs, 32, seed))]
    elif name == "gamal_m2":
        est = [("et", ExtraTreesClassifier(n_estimators=100, criterion="gini", max_depth=None, min_samples_split=2, min_samples_leaf=1,
                                           max_features="sqrt", bootstrap=False, random_state=42)),
               ("ada_rf", AdaBoostClassifier(estimator=RandomForestClassifier(n_estimators=10, criterion="gini", max_features="sqrt", bootstrap=True),
                                             n_estimators=50, learning_rate=1.0, random_state=42)),
               ("ada_et", AdaBoostClassifier(estimator=ExtraTreesClassifier(n_estimators=100, criterion="gini", max_features="sqrt", bootstrap=False),
                                             n_estimators=50, learning_rate=1.0, random_state=42))]
    else:
        raise ValueError(name)
    return StackingClassifier(estimators=est, final_estimator=_meta(seed), stack_method="auto", passthrough=False, n_jobs=n_jobs)
