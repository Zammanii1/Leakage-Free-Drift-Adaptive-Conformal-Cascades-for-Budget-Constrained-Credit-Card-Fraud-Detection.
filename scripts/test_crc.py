"""Tests of the CRC threshold code (methodology: check (a) +1, (b) which class each threshold uses, (c) re-apply to calibration)
plus a simulation of the guarantee under exchangeable data."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.conformal.crc import crc_tau1, crc_tau2

rng = np.random.default_rng(0)
bad1 = bad2 = badc = 0
N = 3000
for _ in range(N):
    n = int(rng.integers(1, 60))
    s = np.round(rng.random(n), int(rng.integers(1, 4)))               # many ties
    w = rng.random(n) + 0.1 if rng.random() < 0.5 else np.ones(n)
    beta = float(rng.choice([0.02, 0.05, 0.1, 0.3])); alpha = float(rng.choice([0.005, 0.01, 0.05, 0.2]))
    W = w.sum()
    # ---- tau1: largest candidate satisfying [sum w 1(s<tau) + 1] / [W + 1] <= beta
    cand = np.unique(np.concatenate([s, np.nextafter(s, np.inf), [-np.inf, np.inf]]))
    ok1 = [c for c in cand if (w[s < c].sum() + 1) / (W + 1) <= beta + 1e-12]
    exp1 = max(ok1) if ok1 else -np.inf
    t1 = crc_tau1(s, beta, w)
    bad1 += not (t1 == exp1)
    # ---- tau2: smallest candidate (distinct score or +inf) satisfying [sum w 1(s>=tau) + 1] / [W + 1] <= alpha
    cand2 = np.unique(np.concatenate([s, [np.inf]]))
    ok2 = [c for c in cand2 if (w[s >= c].sum() + 1) / (W + 1) <= alpha + 1e-12]
    exp2 = min(ok2) if ok2 else np.inf
    t2 = crc_tau2(s, alpha, w)
    bad2 += not (t2 == exp2)
    # ---- check (c): re-applied to the calibration window the rates are within the targets (unweighted case)
    if np.all(w == 1):
        miss = np.mean(s < t1) if np.isfinite(t1) or t1 == np.inf else 0.0
        far = np.mean(s >= t2)
        badc += not (miss <= beta + 1e-12 and far <= alpha + 1e-12)
print(f"tau1 mismatches vs brute force: {bad1}/{N}; tau2 mismatches: {bad2}/{N}; re-application violations: {badc}")
assert bad1 == 0 and bad2 == 0 and badc == 0

# guarantee under exchangeability: mean false-alert rate on fresh data <= alpha
for n_cal, alpha in ((200, 0.05), (1000, 0.01), (5000, 0.005)):
    fars = []
    for _ in range(4000):
        cal = rng.normal(size=n_cal); test = rng.normal(size=2000)
        fars.append(np.mean(test >= crc_tau2(cal, alpha)))
    print(f"exchangeable simulation n_cal={n_cal:5d} alpha={alpha}: mean test false-alert rate = {np.mean(fars):.5f} (<= alpha: {np.mean(fars) <= alpha + 3e-4})")
    fm = []
    for _ in range(4000):
        cal = rng.normal(size=n_cal); test = rng.normal(size=2000)
        fm.append(np.mean(test < crc_tau1(cal, alpha)))
    print(f"                      tau1 mean miss rate  = {np.mean(fm):.5f}")
print("CRC TESTS PASSED")
