"""Stage 4 / Test 1: full cascade and ablations A1-A4 on the five leakage-free folds (resumable).

Usage: python scripts/stage4_cascade.py A --seeds 0 1 2 [--folds 1 2 3 4 5]
Outputs (results/leakage_free/):
  cascade_<D>.csv                       one row per (fold, seed, variant); variants A1, A2, A3, A4 (+ A4 sensitivity rows on fold 5)
  scores/<D>_cascade_f<k>_s<seed>.npz   Stage 1 and Stage 2 scores of the calibration and test windows
Everything that sets a threshold or a conformal quantile uses the calibration window only.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_settings  # noqa: E402
from src.conformal.crc import crc_tau1, crc_tau2  # noqa: E402
from src.conformal.mondrian import MondrianSets  # noqa: E402
from src.data.features import BUILDERS  # noqa: E402
from src.data.dataset_b import load_B, fit_B, transform_B  # noqa: E402
from src.metrics.metrics import evaluate  # noqa: E402
from src.models.stack import TimeOrderedStack  # noqa: E402
from src.splits.blocks import sort_by_time, block_edges, forward_chaining_folds  # noqa: E402
from src.splits.leakage import leakage_check  # noqa: E402

SPEC = {"A": dict(time="Time", y="Class", amount="Amount", file="data/raw/creditcard.csv"),
        "C": dict(time="TX_TIME_SECONDS", y="TX_FRAUD", amount="TX_AMOUNT", file="data/raw/simulated_drift.csv"),
        "B": dict(time="TransactionDT", y="isFraud", amount="TransactionAmt", file=None)}


def stage1_model(cfg, seed, ytr):
    p = cfg["models"]["stage1_lightgbm"]
    nf = int((ytr == 1).sum())
    return LGBMClassifier(num_leaves=p["num_leaves"], n_estimators=p["n_estimators"], learning_rate=p["learning_rate"],
                          reg_lambda=p.get("reg_lambda", 0.0), scale_pos_weight=(len(ytr) - nf) / max(1, nf),
                          random_state=seed, n_jobs=1, verbose=-1)


def decide(variant, s1c, s2c, yc, s1t, s2t, alpha, beta, eps_unused=None):
    """Thresholds from the calibration window only; returns alert, escalated, final score (test) and the thresholds."""
    leg = yc == 0
    n_leg = int(leg.sum())
    if variant == "A1":
        tau2 = crc_tau2(s1c[leg], alpha)
        return s1t >= tau2, np.ones(len(s1t), bool), s1t, s1c, {"tau1": np.nan, "tau2": tau2}
    if variant == "A2":
        tau2 = crc_tau2(s2c[leg], alpha)
        return s2t >= tau2, np.ones(len(s2t), bool), s2t, s2c, {"tau1": np.nan, "tau2": tau2}
    corr = 1.0 if variant == "A4" else 0.0          # A3: plain empirical quantile, no "+1"
    tau1 = crc_tau1(s1c[yc == 1], beta, correction=corr)
    esc_c = s1c >= tau1
    tau2 = crc_tau2(s2c[leg & esc_c], alpha, w_total=n_leg, correction=corr)
    esc_t = s1t >= tau1
    alert = esc_t & (s2t >= tau2)
    return alert, esc_t, np.where(esc_t, s2t, s1t), np.where(esc_c, s2c, s1c), {"tau1": tau1, "tau2": tau2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=list(SPEC))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    a = ap.parse_args()

    cfg = load_settings()
    sp = SPEC[a.dataset]
    alpha, beta = cfg["design"]["alpha"]["main"], cfg["design"]["beta"]["main"]
    c_alert, b, eps = cfg["design"]["cost_alert"]["main"], cfg["design"]["budget_per_1000"]["main"], cfg["design"]["epsilon"]["main"]
    out_dir = ROOT / "results" / "leakage_free"
    (out_dir / "scores").mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"cascade_{a.dataset}.csv"
    rows = pd.read_csv(csv_path).to_dict("records") if csv_path.exists() else []
    done = {(r["fold"], r["seed"]) for r in rows}

    if a.dataset == "B":                              # matrices prepared per fold by scripts/prepare_B_fold.py (lean process)
        assert len(a.folds) == 1, "Dataset B: one fold per process"
        pre = ROOT / "data" / "processed" / f"B_fold{a.folds[0]}"
        df = None
        orig_rate = float((pre / "orig_rate.txt").read_text())
        t, y, amount, X = (np.load(pre / n) for n in ("t.npy", "y.npy", "amount.npy", "X.npy"))
    else:
        raw = pd.read_csv(ROOT / sp["file"], parse_dates=["TX_DATETIME"] if a.dataset == "C" else None)
        orig_rate = float(raw[sp["y"]].mean())
        df = sort_by_time(raw, sp["time"])
        del raw
    if a.dataset != "B":
        t = df[sp["time"]].to_numpy()
        y = df[sp["y"]].to_numpy().astype(int)
        amount = df[sp["amount"]].to_numpy().astype(float)
        X = BUILDERS[a.dataset](df).to_numpy(dtype=float)
    edges = block_edges(t, cfg["protocol"]["n_blocks"])
    folds = [f for f in forward_chaining_folds(edges, cfg["protocol"]["folds"]) if f.fold in a.folds]

    for f in folds:
        todo = [s for s in a.seeds if (f.fold, s) not in done]
        if not todo:
            continue
        chk = leakage_check(train_ids=f.train_idx, cal_ids=f.cal_idx, test_ids=f.test_idx, time=t, y=y,
                            original_fraud_rate=orig_rate, is_synthetic=np.zeros(len(y), dtype=bool))
        assert chk["leakage_free"], f"fold {f.fold} failed the leakage check"
        Xtr, ytr, Xc, yc, Xt, yt = X[f.train_idx], y[f.train_idx], X[f.cal_idx], y[f.cal_idx], X[f.test_idx], y[f.test_idx]
        if a.dataset == "B":
            del X
        amt_t = amount[f.test_idx]

        # Stage 1 (no random component at the fixed settings: fitted once per fold, shared by all seeds)
        t0 = time.perf_counter()
        m1 = stage1_model(cfg, 0, ytr).fit(Xtr, ytr)
        t_s1_train = time.perf_counter() - t0
        s1c, t1 = m1.predict_proba(Xc)[:, 1], time.perf_counter()
        s1t = m1.predict_proba(Xt)[:, 1]
        t_s1_batch = time.perf_counter() - t1
        cache = {}

        for seed in todo:
            stack = TimeOrderedStack(cfg, seed).fit(Xtr, ytr, cache)
            s2c, s2t = stack.predict_proba(Xc), None
            t2 = time.perf_counter()
            s2t = stack.predict_proba(Xt)
            t_s2_batch_all = time.perf_counter() - t2

            lat = {}
            if seed == todo[0]:                            # latency/throughput do not depend on the seed: measured once per fold
                n = 1000
                l1, l2, lc = [], [], []
                tau1_main = crc_tau1(s1c[yc == 1], beta)
                for i in range(n):
                    r = Xt[i:i + 1]
                    q = time.perf_counter(); m1.predict_proba(r); l1.append(time.perf_counter() - q)
                    q = time.perf_counter(); stack.predict_proba(r); l2.append(time.perf_counter() - q)
                    q = time.perf_counter()
                    p1 = m1.predict_proba(r)[0, 1]
                    if p1 >= tau1_main:
                        stack.predict_proba(r)
                    lc.append(time.perf_counter() - q)
                esc_t_main = s1t >= tau1_main
                q = time.perf_counter()
                if esc_t_main.any():
                    stack.predict_proba(Xt[esc_t_main])
                t_casc = t_s1_batch + (time.perf_counter() - q)
                lat = {"A1": (l1, len(yt) / t_s1_batch), "A2": (l2, len(yt) / t_s2_batch_all),
                       "A3": (lc, len(yt) / t_casc), "A4": (lc, len(yt) / t_casc)}

            def one(variant, alpha_=alpha, beta_=beta, ca=c_alert, b_=b, eps_=eps, label=""):
                alert, esc, p_final, p_final_c, th = decide(variant, s1c, s2c, yc, s1t, s2t, alpha_, beta_)
                res = evaluate(yt, p_final, amt_t, alert, ca, b_)
                res.update(MondrianSets(eps_).fit(p_final_c, yc).evaluate(p_final, yt))
                res.update({"dataset": a.dataset, "fold": f.fold, "seed": seed, "variant": variant, "sensitivity": label,
                            "alpha": alpha_, "beta": beta_, "c_alert": ca, "b": b_, "epsilon": eps_, **th,
                            "far_over_alpha": res["false_alert_rate"] / alpha_,
                            "escalation_rate": float(esc.mean()),
                            "stage1_miss_rate_test": float((~esc[yt == 1]).mean()),
                            "stage1_train_s": t_s1_train, "stage2_train_s": stack.train_time,
                            "total_train_s": {"A1": t_s1_train, "A2": stack.train_time}.get(variant, t_s1_train + stack.train_time),
                            "n_train": len(ytr), "n_train_fraud": int(ytr.sum()), "n_cal_fraud": int(yc.sum()),
                            "leakage_free": chk["leakage_free"]})
                if variant in lat:
                    l, thr = lat[variant]
                    res.update({"latency_ms_median": float(np.median(l) * 1000), "latency_ms_p95": float(np.percentile(l, 95) * 1000),
                                "throughput_tx_per_s": float(thr)})
                return res

            for v in ("A1", "A2", "A3", "A4"):
                rows.append(one(v))
            if f.fold == 5 and seed == 0:        # sensitivity runs, A4 only, fold 5
                for lab, kw in [("alpha=0.001", dict(alpha_=0.001)), ("alpha=0.01", dict(alpha_=0.01)),
                                ("beta=0.02", dict(beta_=0.02)), ("beta=0.10", dict(beta_=0.10)),
                                ("c_alert=2", dict(ca=2.0)), ("c_alert=10", dict(ca=10.0)),
                                ("b=1", dict(b_=1)), ("b=10", dict(b_=10)), ("epsilon=0.10", dict(eps_=0.10))]:
                    rows.append(one("A4", label=lab, **kw))
            np.savez_compressed(out_dir / "scores" / f"{a.dataset}_cascade_f{f.fold}_s{seed}.npz",
                                y_cal=yc, s1_cal=s1c, s2_cal=s2c, y_test=yt, s1_test=s1t, s2_test=s2t, test_idx=f.test_idx)
            pd.DataFrame(rows).to_csv(csv_path, index=False)
            r4 = [r for r in rows if r["fold"] == f.fold and r["seed"] == seed and r["variant"] == "A4" and not r["sensitivity"]][0]
            print(f"{a.dataset} fold {f.fold} seed {seed}: A4 AUPRC {r4['auprc']:.3f} recall {r4['recall']:.3f} FAR {r4['false_alert_rate']:.4f} "
                  f"esc {r4['escalation_rate']:.3f} tau1 {r4['tau1']:.4f} tau2 {r4['tau2']:.4f} cov {r4['coverage']:.3f} "
                  f"train s1 {t_s1_train:.0f}s stage2 {stack.train_time:.0f}s peak_rss_gb {__import__('resource').getrusage(__import__('resource').RUSAGE_SELF).ru_maxrss / 1e6:.1f}", flush=True)
            del stack
    print("saved", csv_path)


if __name__ == "__main__":
    main()
