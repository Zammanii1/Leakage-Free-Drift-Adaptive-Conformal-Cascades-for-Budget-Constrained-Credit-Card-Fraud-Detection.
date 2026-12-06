"""Class-conditional (Mondrian) conformal prediction sets (methodology Objective 1, item 6).

Nonconformity score of a transaction with fraud probability p:  for label fraud: 1 - p ;  for label legitimate: p.
For each class k the p-value of a new transaction is
    pval_k = ( #{calibration transactions of class k with nonconformity >= the new one's} + 1 ) / ( n_k + 1 )
and label k is in the set when pval_k > epsilon. Coverage per class is then at least 1 - epsilon
(under exchangeability). The set is {legit}, {fraud}, {legit, fraud} (uncertain) or empty.
Only calibration data may be passed to fit().
"""
import numpy as np


class MondrianSets:
    def __init__(self, epsilon=0.05):
        self.epsilon = epsilon

    def fit(self, p_cal, y_cal):
        p_cal, y_cal = np.asarray(p_cal, float), np.asarray(y_cal)
        self.nc_legit = np.sort(p_cal[y_cal == 0])          # nonconformity for label 0 is p
        self.nc_fraud = np.sort(1.0 - p_cal[y_cal == 1])    # nonconformity for label 1 is 1 - p
        return self

    @staticmethod
    def _pval(sorted_nc, nc_new):
        n = len(sorted_nc)
        ge = n - np.searchsorted(sorted_nc, nc_new, side="left")   # count with nonconformity >= new
        return (ge + 1.0) / (n + 1.0)

    def predict_sets(self, p):
        p = np.asarray(p, float)
        in0 = self._pval(self.nc_legit, p) > self.epsilon
        in1 = self._pval(self.nc_fraud, 1.0 - p) > self.epsilon
        return in0, in1

    def evaluate(self, p, y):
        in0, in1 = self.predict_sets(p)
        y = np.asarray(y)
        cover = np.where(y == 1, in1, in0)
        size = in0.astype(int) + in1.astype(int)
        return {"coverage": float(cover.mean()),
                "coverage_legit": float(cover[y == 0].mean()), "coverage_fraud": float(cover[y == 1].mean()),
                "mean_set_size": float(size.mean()), "share_two_label_sets": float((size == 2).mean()),
                "share_empty_sets": float((size == 0).mean())}
