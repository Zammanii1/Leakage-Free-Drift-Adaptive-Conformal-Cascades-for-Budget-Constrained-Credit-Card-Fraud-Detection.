"""Stage 2: cost-sensitive LightGBM and XGBoost baselines on the five forward-chaining folds (leakage-free).

Usage: python scripts/stage2_baselines.py A --seeds 0 --models lightgbm xgboost
Outputs (results/leakage_free/):
  baselines_<D>.csv                    one row per (fold, seed, model)
  scores/<D>_<model>_f<k>_s<seed>.npz  calibration and test scores, kept for Stage 3 (CRC threshold)
The leakage check is run on every fold and the script stops if any fold is not leakage-free.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_settings  # noqa: E402
from src.data.features import BUILDERS  # noqa: E402
from src.data.dataset_b import load_B, fit_B, transform_B  # noqa: E402
from src.metrics.metrics import evaluate  # noqa: E402
from src.models.baselines import make_model, scale_pos_weight, cost_optimal_threshold  # noqa: E402
from src.splits.blocks import sort_by_time, block_edges, forward_chaining_folds  # noqa: E402
from src.splits.leakage import leakage_check  # noqa: E402

SPEC = {"A": dict(time="Time", y="Class", amount="Amount", file="data/raw/creditcard.csv"),
        "C": dict(time="TX_TIME_SECONDS", y="TX_FRAUD", amount="TX_AMOUNT", file="data/raw/simulated_drift.csv"),
        "B": dict(time="TransactionDT", y="isFraud", amount="TransactionAmt", file=None)}


def load(key):
    sp = SPEC[key]
    if key == "B":                                   # already sorted by time; encoder is fitted per fold on its training window
        df = load_B(load_settings())
        return df, float(df[sp["y"]].mean())
    df = pd.read_csv(ROOT / sp["file"], parse_dates=["TX_DATETIME"] if key == "C" else None)
    orig_rate = float(df[sp["y"]].mean())
    return sort_by_time(df, sp["time"]), orig_rate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=list(SPEC))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--models", nargs="+", default=["lightgbm", "xgboost"])
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    cfg = load_settings()
    sp = SPEC[a.dataset]
    c_alert = cfg["design"]["cost_alert"]["main"]
    b = cfg["design"]["budget_per_1000"]["main"]
    out_dir = ROOT / "results" / "leakage_free"
    (out_dir / "scores").mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"baselines_{a.dataset}{a.tag}.csv"

    df, orig_rate = load(a.dataset)
    t = df[sp["time"]].to_numpy()
    y = df[sp["y"]].to_numpy().astype(int)
    amount = df[sp["amount"]].to_numpy().astype(float)
    t0 = time.perf_counter()
    if a.dataset != "B":
        Xv = BUILDERS[a.dataset](df).to_numpy(dtype=float)
        print(f"features {Xv.shape} built in {time.perf_counter() - t0:.1f}s", flush=True)
    edges = block_edges(t, cfg["protocol"]["n_blocks"])
    folds = [f for f in forward_chaining_folds(edges, cfg["protocol"]["folds"]) if f.fold in a.folds]

    rows = []
    for f in folds:
        chk = leakage_check(train_ids=f.train_idx, cal_ids=f.cal_idx, test_ids=f.test_idx, time=t, y=y,
                            original_fraud_rate=orig_rate, is_synthetic=np.zeros(len(df), dtype=bool))
        assert chk["leakage_free"], f"fold {f.fold} failed the leakage check: {chk}"
        if a.dataset == "B":                          # encoder and 90%-missing rule fitted on this fold's training window only
            enc = fit_B(df, f.train_idx)
            Xv = transform_B(df, enc)
            print(f"fold {f.fold}: {Xv.shape[1]} features kept, {len(enc['dropped'])} dropped", flush=True)
        ytr, yc, yte = y[f.train_idx], y[f.cal_idx], y[f.test_idx]
        spw = scale_pos_weight(ytr)
        for name in a.models:
            for seed in a.seeds:
                model = make_model(name, seed, spw, cfg)
                t1 = time.perf_counter()
                model.fit(Xv[f.train_idx], ytr)
                train_s = time.perf_counter() - t1
                s_cal = model.predict_proba(Xv[f.cal_idx])[:, 1]
                t2 = time.perf_counter()
                s_te = model.predict_proba(Xv[f.test_idx])[:, 1]
                throughput = len(f.test_idx) / (time.perf_counter() - t2)
                thr, cal_cost = cost_optimal_threshold(yc, s_cal, amount[f.cal_idx], c_alert)
                alert = s_te >= thr
                res = evaluate(yte, s_te, amount[f.test_idx], alert, c_alert, b)
                # latency: 1,000 single-row calls
                lat = []
                for i in range(1000):
                    r = Xv[f.test_idx[i]:f.test_idx[i] + 1]
                    t3 = time.perf_counter()
                    model.predict_proba(r)
                    lat.append((time.perf_counter() - t3) * 1000)
                res.update({"dataset": a.dataset, "fold": f.fold, "seed": seed, "model": name,
                            "scale_pos_weight": spw, "threshold": thr, "cal_cost": cal_cost,
                            "train_time_s": train_s, "throughput_tx_per_s": throughput,
                            "latency_ms_median": float(np.median(lat)), "latency_ms_p95": float(np.percentile(lat, 95)),
                            "n_train": len(f.train_idx), "n_train_fraud": int(ytr.sum()),
                            "n_cal_fraud": int(yc.sum()), "leakage_free": chk["leakage_free"]})
                rows.append(res)
                np.savez_compressed(out_dir / "scores" / f"{a.dataset}_{name}_f{f.fold}_s{seed}.npz",
                                    y_cal=yc, s_cal=s_cal, amt_cal=amount[f.cal_idx],
                                    y_test=yte, s_test=s_te, amt_test=amount[f.test_idx], test_idx=f.test_idx)
                pd.DataFrame(rows).to_csv(csv_path, index=False)
                print(f"{a.dataset} fold {f.fold} {name:8s} seed {seed}: AUPRC {res['auprc']:.3f} MCC {res['mcc']:.3f} "
                      f"recall {res['recall']:.3f} FAR {res['false_alert_rate']:.4f} savings {res['savings']:.3f} "
                      f"train {train_s:.0f}s", flush=True)
    print("saved", csv_path)


if __name__ == "__main__":
    main()
