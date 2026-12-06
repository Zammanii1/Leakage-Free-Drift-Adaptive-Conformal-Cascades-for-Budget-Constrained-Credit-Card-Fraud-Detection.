"""Conformal Risk Control thresholds for the cascade (methodology Objective 1, items 3, 4 and 8).

tau1 (escalation threshold, uses calibration FRAUDS only)
    largest tau with   [ sum_i w_i * 1(s1_i < tau) + 1 ] / [ sum_i w_i + 1 ]  <=  beta
    Escalate when s1 >= tau1. The share of frauds not escalated is then at most beta.

tau2 (alert threshold, uses calibration LEGITIMATE transactions only)
    smallest tau with  [ sum_j w_j * 1(escalated_j and s2_j >= tau) + 1 ] / [ sum_j w_j + 1 ]  <=  alpha
    Alert when s2 >= tau2. The share of legitimate transactions alerted is then at most alpha.

The "+1" appears in the numerator and in the denominator. w_i = 1 in the static case; the drift stage
passes w = rho ** age. Only calibration data may be passed to these functions, never test data.
correction=1.0 is the conformal "+1"; correction=0.0 gives the plain empirical quantile rule used only by ablation A3.
Returned value +inf for tau2 means "no score can satisfy the condition: raise no alert"; -inf for tau1 means
"escalate everything".
"""
import numpy as np


def crc_tau1(s_fraud, beta, w=None, correction=1.0):
    s = np.asarray(s_fraud, dtype=float)
    w = np.ones_like(s) if w is None else np.asarray(w, dtype=float)
    if len(s) == 0:
        return -np.inf
    order = np.argsort(s, kind="mergesort")
    s, w = s[order], w[order]
    W = w.sum()
    M = beta * (W + correction) - correction   # max allowed weight strictly below tau (correction = 1: the "+1")
    if M < 0:
        return -np.inf                   # even with nothing missed, 1/(W+1) > beta
    vals, idx = np.unique(s, return_index=True)       # distinct score values, ascending
    cum = np.cumsum(w)
    # weight of items <= each distinct value
    last = np.append(idx[1:], len(s)) - 1
    w_le = cum[last]
    over = np.where(w_le > M + 1e-12)[0]
    if len(over) == 0:
        return np.inf                    # allowed to miss everything (beta >= 1)
    return float(vals[over[0]])          # smallest value whose inclusion would exceed the allowance


def crc_tau2(s_legit_escalated, alpha, w=None, w_total=None, correction=1.0):
    """s_legit_escalated: stage-2 scores of calibration legit transactions that were escalated.

    Legitimate transactions that were not escalated cannot raise an alert; they enter the denominator only.
    Pass w_total = total weight of ALL calibration legit transactions (escalated or not); if None the
    scores given are taken to be all calibration legit transactions.
    """
    s = np.asarray(s_legit_escalated, dtype=float)
    w = np.ones_like(s) if w is None else np.asarray(w, dtype=float)
    W = w.sum() if w_total is None else float(w_total)
    M = alpha * (W + correction) - correction   # max allowed weight of calibration alerts (correction = 1: the "+1")
    if M < 0:
        return np.inf                    # even with no alert, 1/(W+1) > alpha
    if len(s) == 0:
        return -np.inf                   # nothing could alert on calibration; any threshold satisfies it
    order = np.argsort(s, kind="mergesort")            # ascending
    s, w = s[order], w[order]
    cum = np.cumsum(w)
    vals, first = np.unique(s, return_index=True)      # distinct values, ascending
    below = np.where(first > 0, cum[np.maximum(first - 1, 0)], 0.0)   # weight strictly below each value
    w_ge = cum[-1] - below                             # weight of items >= each value (falls as value rises)
    ok = np.where(w_ge <= M + 1e-12)[0]
    if len(ok) == 0:
        return np.inf
    return float(vals[ok[0]])            # smallest distinct value whose alert weight is within the allowance
