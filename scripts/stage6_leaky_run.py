"""Test 2 (LEAKY protocol): cost-sensitive LightGBM, XGBoost and the cascade variants A1-A4 on the SMOTE-then-split data of Gamal et al.

Usage: python scripts/stage6_leaky_run.py A --seeds 0 1 2 3 4
EVERY RESULT FROM THIS SCRIPT IS LEAKY. Outputs: results/leaky/leaky_<D>.csv (one row per seed x system), results/leaky/leaky_<D>_checks.csv.
Never combine with results/leakage_free/; the only use is leakage inflation. Resumable per seed.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from src.config import load_settings  # noqa: E402
from src.conformal.mondrian import MondrianSets  # noqa: E402
from src.metrics.metrics import evaluate  # noqa: E402
from src.models.baselines import make_model, scale_pos_weight, cost_optimal_threshold  # noqa: E402
from src.models.stack import TimeOrderedStack  # noqa: E402
from src.protocols.leaky import build_leaky, load_raw_features  # noqa: E402
from stage4_cascade import decide, stage1_model  # noqa: E402

OUT = ROOT / "results" / "leaky"


def latency_ms(fn, X, n=300):
    ts = []
    for i in range(n):
        t0 = time.perf_counter(); fn(X[i:i + 1]); ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["A", "B", "C"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--systems", nargs="+", default=["lightgbm", "xgboost", "cascade"])
    a = ap.parse_args()
    cfg = load_settings()
    alpha, beta = cfg["design"]["alpha"]["main"], cfg["design"]["beta"]["main"]
    ca, b, eps = cfg["design"]["cost_alert"]["main"], cfg["design"]["budget_per_1000"]["main"], cfg["design"]["epsilon"]["main"]
    OUT.mkdir(parents=True, exist_ok=True)
    path, cpath = OUT / f"leaky_{a.dataset}.csv", OUT / f"leaky_{a.dataset}_checks.csv"
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    checks = pd.read_csv(cpath).to_dict("records") if cpath.exists() else []
    done = {(r["seed"], r["system"]) for r in rows}
    raw = None
    for seed in a.seeds:
        want = [s for s in (["lightgbm", "xgboost"] + ["A1", "A2", "A3", "A4"] if "cascade" in a.systems else []) if False]
        todo_sys = [s for s in a.systems if s in ("lightgbm", "xgboost")] + (["A1", "A2", "A3", "A4"] if "cascade" in a.systems else [])
        if all((seed, s) in done for s in todo_sys):
            continue
        if raw is None:
            raw = load_raw_features(a.dataset, cfg)
        d = build_leaky(a.dataset, cfg, seed, raw=raw)
        if not any(c["seed"] == seed for c in checks):
            checks.append({**d["counts"], **{k: v for k, v in d["leakage_check"].items()}, "LEAKY": True})
            pd.DataFrame(checks).to_csv(cpath, index=False)
        Xf, yf, Xc, yc, Xt, yt, amt_t = d["Xfit"], d["yfit"], d["Xcal"], d["ycal"], d["Xte"], d["yte"], d["amt_te"]
        print(f"LEAKY {a.dataset} seed {seed}: fit {Xf.shape} cal {Xc.shape} test {Xt.shape}; leakage_free={d['leakage_check']['leakage_free']}", flush=True)
        base = {"dataset": a.dataset, "seed": seed, "protocol": "LEAKY", "n_fit": len(yf), "n_test": len(yt),
                "test_fraud": int(yt.sum()), "leakage_free": bool(d["leakage_check"]["leakage_free"])}

        for name in ("lightgbm", "xgboost"):
            if name not in a.systems or (seed, name) in done:
                continue
            m = make_model(name, seed, scale_pos_weight(yf), cfg)
            t0 = time.perf_counter(); m.fit(Xf, yf); tt = time.perf_counter() - t0
            sc, st = m.predict_proba(Xc)[:, 1], m.predict_proba(Xt)[:, 1]
            thr, _ = cost_optimal_threshold(yc, sc, d["amt_cal"], ca)
            r = evaluate(yt, st, amt_t, st >= thr, ca, b)
            r.update({**base, "system": name, "train_time_s": tt, "threshold": thr, "latency_ms_median": latency_ms(lambda z: m.predict_proba(z), Xt)})
            rows.append(r); pd.DataFrame(rows).to_csv(path, index=False)
            print(f"  {name}: AUPRC {r['auprc']:.3f} MCC {r['mcc']:.3f} recall {r['recall']:.3f} savings {r['savings']:.3f}", flush=True)

        if "cascade" in a.systems and not all((seed, v) in done for v in ("A1", "A2", "A3", "A4")):
            t0 = time.perf_counter(); m1 = stage1_model(cfg, 0, yf).fit(Xf, yf); t1 = time.perf_counter() - t0
            stack = TimeOrderedStack(cfg, seed).fit(Xf, yf)
            s1c, s1t = m1.predict_proba(Xc)[:, 1], m1.predict_proba(Xt)[:, 1]
            s2c, s2t = stack.predict_proba(Xc), stack.predict_proba(Xt)
            for v in ("A1", "A2", "A3", "A4"):
                alert, esc, p_final, p_final_c, th = decide(v, s1c, s2c, yc, s1t, s2t, alpha, beta)
                r = evaluate(yt, p_final, amt_t, alert, ca, b)
                r.update(MondrianSets(eps).fit(p_final_c, yc).evaluate(p_final, yt))
                lat = {"A1": lambda z: m1.predict_proba(z), "A2": lambda z: stack.predict_proba(z),
                       "A3": lambda z: stack.predict_proba(z) if m1.predict_proba(z)[0, 1] >= th["tau1"] else None,
                       "A4": lambda z: stack.predict_proba(z) if m1.predict_proba(z)[0, 1] >= th["tau1"] else None}[v]
                r.update({**base, "system": v, "tau1": th["tau1"], "tau2": th["tau2"], "escalation_rate": float(esc.mean()),
                          "far_over_alpha": r["false_alert_rate"] / alpha, "stage1_train_s": t1, "stage2_train_s": stack.train_time,
                          "latency_ms_median": latency_ms(lat, Xt)})
                rows.append(r)
            pd.DataFrame(rows).to_csv(path, index=False)
            r4 = [r for r in rows if r["seed"] == seed and r["system"] == "A4"][0]
            print(f"  A4: AUPRC {r4['auprc']:.3f} MCC {r4['mcc']:.3f} recall {r4['recall']:.3f} FAR {r4['false_alert_rate']:.4f} esc {r4['escalation_rate']:.3f}", flush=True)
            del stack
    print("saved", path)


if __name__ == "__main__":
    main()
