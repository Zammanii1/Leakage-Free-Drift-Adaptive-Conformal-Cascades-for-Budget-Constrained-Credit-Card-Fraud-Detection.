"""Drift monitor (methodology Objective 1, item 7): three signals evaluated at the end of every batch.

(a) label-free two-sample Kolmogorov-Smirnov test: 2,000 random Stage 1 scores from the batch against 2,000 from the
    reference window (drift if p < 0.01);
(b) ADWIN (delta = 0.002) on the false-alert indicator of legitimate transactions;
(c) ADWIN (delta = 0.002) on the Stage 1 miss indicator of frauds (1 = fraud not escalated).
Labels of a batch are used only from the end of the next batch (the caller passes them one batch late).
"""
import numpy as np
from river.drift import ADWIN
from scipy.stats import ks_2samp


class DriftMonitor:
    def __init__(self, ks_p=0.01, ks_n=2000, delta=0.002, seed=0):
        self.ks_p, self.ks_n, self.delta = ks_p, ks_n, delta
        self.rng = np.random.default_rng(seed)
        self.reset_adwin()

    def reset_adwin(self):
        self.adwin_fa = ADWIN(delta=self.delta)
        self.adwin_miss = ADWIN(delta=self.delta)

    def ks(self, s1_batch, s1_ref):
        a = self.rng.choice(s1_batch, min(self.ks_n, len(s1_batch)), replace=False)
        b = self.rng.choice(s1_ref, min(self.ks_n, len(s1_ref)), replace=False)
        p = float(ks_2samp(a, b).pvalue)
        return p, p < self.ks_p

    def update_labelled(self, fa_indicators, miss_indicators):
        """Feed the labelled batch (in time order). Returns (false-alert ADWIN fired, miss ADWIN fired)."""
        fa = miss = False
        for x in fa_indicators:
            self.adwin_fa.update(int(x))
            fa = fa or self.adwin_fa.drift_detected
        for x in miss_indicators:
            self.adwin_miss.update(int(x))
            miss = miss or self.adwin_miss.drift_detected
        return bool(fa), bool(miss)
