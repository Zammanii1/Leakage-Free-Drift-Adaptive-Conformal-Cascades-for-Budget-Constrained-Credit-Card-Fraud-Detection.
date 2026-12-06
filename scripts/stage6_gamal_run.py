"""Gamal et al. (2026) Model 1 and Model 2, re-implemented from their Tables 5 and 6 (src/models/gamal.py). Designed to run on a GPU machine.

Leakage-free protocol (Test 1 folds, one seed per fold as the methodology allows for the Gamal models):
    python scripts/stage6_gamal_run.py A --protocol leakage_free --models gamal_m1 gamal_m2
LEAKY protocol (Test 2, SMOTE then random 80:20 split, seeds 0-4):
    python scripts/stage6_gamal_run.py A --protocol leaky --seeds 0 1 2 3 4

Writes one .npz of calibration and test scores per run under results/gamal/<protocol>/ and skips runs already done (safe to stop and restart).
Preprocessing for the leakage-free protocol: median imputation and standardisation fitted on the training window only.
For Dataset B use --b_recent_fraction 0.5 only if one fold of Model 1 would take more than 24 hours (methodology rule; record it).
Send the results/gamal folder back; scripts/stage6_gamal_metrics.py turns it into metrics.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_settings  # noqa: E402
from src.data.features import BUILDERS  # noqa: E402
from src.models.gamal import make_gamal  # noqa: E402
from src.splits.blocks import sort_by_time, block_edges, forward_chaining_folds  # noqa: E402
from src.splits.leakage import leakage_check  # noqa: E402

SPEC = {"A": dict(time="Time", y="Class", amount="Amount", file="data/raw/creditcard.csv"),
        "C": dict(time="TX_TIME_SECONDS", y="TX_FRAUD", amount="TX_AMOUNT", file="data/raw/simulated_drift.csv"),
        "B": dict(time="TransactionDT", y="isFraud", amount="TransactionAmt", file=None)}


def device():
    import tensorflow as tf
    g = tf.config.list_physical_devices("GPU")
    return "GPU: " + ", ".join(x.name for x in g) if g else "CPU only"


def leakage_free(a, cfg):
    sp = SPEC[a.dataset]
    out = ROOT / "results" / ("gamal_debug" if a.debug_rows else "gamal") / "leakage_free"; out.mkdir(parents=True, exist_ok=True)
    folds_cfg = cfg["protocol"]["folds"]
    if a.dataset == "B":
        for k in a.folds:                                         # per-fold matrices (encoder fitted on the training window only)
            if not (ROOT / "data" / "processed" / f"B_fold{k}" / "X.npy").exists():
                subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "scripts" / "prepare_B_fold.py"), str(k)], check=True)
        pre1 = ROOT / "data" / "processed" / "B_fold1"
        t, y, amount = (np.load(pre1 / n) for n in ("t.npy", "y.npy", "amount.npy"))
        orig_rate = float((pre1 / "orig_rate.txt").read_text())
    else:
        raw = pd.read_csv(ROOT / sp["file"], parse_dates=["TX_DATETIME"] if a.dataset == "C" else None)
        orig_rate = float(raw[sp["y"]].mean())
        df = sort_by_time(raw, sp["time"]); del raw
        t, y, amount = df[sp["time"]].to_numpy(), df[sp["y"]].to_numpy().astype(int), df[sp["amount"]].to_numpy().astype(float)
        X_all = BUILDERS[a.dataset](df).to_numpy(dtype=float); del df
    edges = block_edges(t, cfg["protocol"]["n_blocks"])
    for f in [f for f in forward_chaining_folds(edges, folds_cfg) if f.fold in a.folds]:
        chk = leakage_check(train_ids=f.train_idx, cal_ids=f.cal_idx, test_ids=f.test_idx, time=t, y=y,
                            original_fraud_rate=orig_rate, is_synthetic=np.zeros(len(y), dtype=bool))
        assert chk["leakage_free"], f"fold {f.fold} failed the leakage check"
        X = np.load(ROOT / "data" / "processed" / f"B_fold{f.fold}" / "X.npy", mmap_mode="r") if a.dataset == "B" else X_all
        tr = f.train_idx
        if a.debug_rows:                                          # smoke test only, never used for results
            tr = tr[-a.debug_rows:]
        if a.b_recent_fraction < 1.0:
            tr = tr[int(len(tr) * (1 - a.b_recent_fraction)):]
        for name in a.models:
            path = out / f"{a.dataset}_{name}_f{f.fold}.npz"
            if path.exists():
                continue
            prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(np.asarray(X[tr], dtype=np.float32))
            Xtr = prep.transform(np.asarray(X[tr], dtype=np.float32)).astype(np.float32)
            Xc, Xt = (prep.transform(np.asarray(X[ix], dtype=np.float32)).astype(np.float32) for ix in (f.cal_idx, f.test_idx))
            t0 = time.perf_counter()
            m = make_gamal(name, a.seed, epochs=a.epochs).fit(Xtr, y[tr])
            fit_s = time.perf_counter() - t0
            t1 = time.perf_counter(); sc = m.predict_proba(Xc)[:, 1]; st = m.predict_proba(Xt)[:, 1]; score_s = time.perf_counter() - t1
            np.savez_compressed(path, y_cal=y[f.cal_idx], s_cal=sc, amt_cal=amount[f.cal_idx], y_test=y[f.test_idx], s_test=st,
                                amt_test=amount[f.test_idx], fit_time_s=fit_s, score_time_s=score_s, n_train=len(tr),
                                device=device(), recent_fraction=a.b_recent_fraction, epochs=a.epochs, seed=a.seed)
            print(f"{a.dataset} {name} fold {f.fold}: train rows {len(tr):,} fit {fit_s:.0f}s ({device()})", flush=True)
            del m


def leaky(a, cfg):
    from src.protocols.leaky import build_leaky, load_raw_features
    out = ROOT / "results" / "gamal" / "leaky"; out.mkdir(parents=True, exist_ok=True)
    raw = None
    for seed in a.seeds:
        todo = [n for n in a.models if not (out / f"{a.dataset}_{n}_s{seed}.npz").exists()]
        if not todo:
            continue
        raw = raw or load_raw_features(a.dataset, cfg)
        d = build_leaky(a.dataset, cfg, seed, raw=raw)                  # LEAKY: SMOTE on the full data, then random split
        for name in todo:
            t0 = time.perf_counter()
            m = make_gamal(name, seed, epochs=a.epochs).fit(d["Xfit"], d["yfit"])
            fit_s = time.perf_counter() - t0
            sc, st = m.predict_proba(d["Xcal"])[:, 1], m.predict_proba(d["Xte"])[:, 1]
            np.savez_compressed(out / f"{a.dataset}_{name}_s{seed}.npz", y_cal=d["ycal"], s_cal=sc, amt_cal=d["amt_cal"], y_test=d["yte"],
                                s_test=st, amt_test=d["amt_te"], fit_time_s=fit_s, n_train=len(d["yfit"]), device=device(), seed=seed,
                                LEAKY=True, epochs=a.epochs)
            print(f"LEAKY {a.dataset} {name} seed {seed}: fit {fit_s:.0f}s ({device()})", flush=True)
            del m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["A", "B", "C"])
    ap.add_argument("--protocol", choices=["leakage_free", "leaky"], required=True)
    ap.add_argument("--models", nargs="+", default=["gamal_m1", "gamal_m2"])
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--seed", type=int, default=0, help="seed of the leakage-free runs (one per fold)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--b_recent_fraction", type=float, default=1.0)
    ap.add_argument("--debug_rows", type=int, default=0, help="smoke test only: train on the last N rows of the window")
    ap.add_argument("--out_suffix", default="", help="smoke test only")
    args = ap.parse_args()
    cfg = load_settings()
    print("device:", device(), flush=True)
    (leakage_free if args.protocol == "leakage_free" else leaky)(args, cfg)
