"""Stage 5 / Test 3: streaming concept-drift experiment, policies P1-P4.

Usage: python scripts/stage5_stream.py C --seeds 0 [--policies P1 P2 P3 P4] [--rho 0.95]
Train on the first 40% of the timeline, calibrate on the next 10%, replay the remaining 50% in batches (days for C, hours for A).
Labels of a batch are usable from the end of the next batch. All design decisions are in settings.yaml (protocol.stream_design).

P1 static          thresholds and models never change.
P2 periodic recal  every k batches, unweighted CRC on the most recent labelled calibration-length window.
P3 periodic retrain every 2k batches, both stages refitted on the latest labelled window (+ calibration window after it).
P4 proposed        KS / ADWIN signals -> weighted CRC recalibration (w = rho**age); retraining rule.

Fitted models are cached on disk (their scores for every row from the calibration window to the end), so the run can resume.
Outputs: results/drift/stream_<D>_batches.csv (one row per policy, seed, batch) and stream_<D>_summary.csv (one row per policy, seed).
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_settings  # noqa: E402
from src.conformal.crc import crc_tau1, crc_tau2  # noqa: E402
from src.data.features import BUILDERS  # noqa: E402
from src.drift.monitor import DriftMonitor  # noqa: E402
from src.models.stack import TimeOrderedStack  # noqa: E402
from src.splits.blocks import sort_by_time  # noqa: E402

SPEC = {"A": dict(time="Time", y="Class", amount="Amount", file="data/raw/creditcard.csv", period=(6, 12)),
        "C": dict(time="TX_TIME_SECONDS", y="TX_FRAUD", amount="TX_AMOUNT", file="data/raw/simulated_drift.csv", period=(7, 14)),
        "B": dict(time="TransactionDT", y="isFraud", amount="TransactionAmt", file="data/raw/train_transaction.csv", period=(7, 14))}
OUT = ROOT / "results" / "drift"


class Prep:
    pass


def prepare(key, cfg):
    sp = SPEC[key]
    p = Prep()
    p.key, p.cfg = key, cfg
    if key == "B":      # only time, label and amount are needed here; window matrices are built per training window by prepare_B_window.py
        df = pd.read_csv(ROOT / sp["file"], usecols=["TransactionID", "TransactionDT", "isFraud", "TransactionAmt"])
        df = df.sort_values("TransactionDT", kind="stable").reset_index(drop=True)   # same order as src.data.dataset_b.load_B
        p.X = None
        p.g = (df["TransactionDT"].to_numpy() // 86400 - 1).astype(int)             # whole days, day 0 = first day of the data
    else:
        df = sort_by_time(pd.read_csv(ROOT / sp["file"], parse_dates=["TX_DATETIME"] if key == "C" else None), sp["time"])
        p.X = BUILDERS[key](df).to_numpy(dtype=float)
        p.g = (df["TX_TIME_DAYS"].to_numpy() if key == "C" else (df["Time"].to_numpy() // 3600)).astype(int)
    p.y = df[sp["y"]].to_numpy().astype(int)
    p.amount = df[sp["amount"]].to_numpy().astype(float)
    p.G = int(p.g.max()) + 1
    p.Lt, p.Lc = int(round(0.4 * p.G)), int(round(0.1 * p.G))
    p.s0 = p.Lt + p.Lc
    p.T = p.G - p.s0
    p.bstart = np.searchsorted(p.g, np.arange(p.G + 1))
    p.drift_batch = (120 - p.s0) if key == "C" else None
    p.period_recal, p.period_retrain = sp["period"]
    (OUT / "model_scores").mkdir(parents=True, exist_ok=True)
    return p


class State:
    """A fitted cascade (Stage 1 + stack) represented by its scores for every row from its calibration window onward."""
    def __init__(self, s1, s2, row0, cal_g0, fit_time):
        self.s1, self.s2, self.row0, self.cal_g0, self.fit_time = s1, s2, row0, cal_g0, fit_time


def get_state(p, a, b, c, seed):
    """Train on global batches [a, b), calibration window [b, c); score all rows from batch b to the end."""
    path = OUT / "model_scores" / f"{p.key}_s{seed}_{a}_{b}_{c}.npz"
    row0 = int(p.bstart[b])
    if path.exists():
        z = np.load(path)
        return State(z["s1"], z["s2"], row0, b, float(z["fit_time"])), False
    tr = slice(int(p.bstart[a]), row0)
    ytr = p.y[tr]
    if p.key == "B":
        wdir = OUT / "tmp_B_window"
        shutil.rmtree(wdir, ignore_errors=True)
        subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "scripts" / "prepare_B_window.py"), str(tr.start), str(row0), str(wdir)],
                       check=True)
        Xall = np.load(wdir / "X.npy")
        Xtr, Xs = Xall[:row0 - tr.start], Xall[row0 - tr.start:]
        del Xall
    else:
        Xtr, Xs = p.X[tr], p.X[row0:]
    pr = p.cfg["models"]["stage1_lightgbm"]
    nf = int(ytr.sum())
    t0 = time.perf_counter()
    m1 = LGBMClassifier(num_leaves=pr["num_leaves"], n_estimators=pr["n_estimators"], learning_rate=pr["learning_rate"],
                        reg_lambda=pr.get("reg_lambda", 0.0), scale_pos_weight=(len(ytr) - nf) / max(1, nf),
                        random_state=0, n_jobs=1, verbose=-1).fit(Xtr, ytr)
    stack = TimeOrderedStack(p.cfg, seed).fit(Xtr, ytr)
    fit_time = time.perf_counter() - t0
    s1 = m1.predict_proba(Xs)[:, 1]
    s2 = stack.predict_proba(Xs)
    np.savez_compressed(path, s1=s1, s2=s2, fit_time=fit_time)
    if p.key == "B":
        shutil.rmtree(OUT / "tmp_B_window", ignore_errors=True)
    print(f"   fitted window train[{a},{b}) cal[{b},{c}) seed {seed}: {fit_time:.0f}s, scored {len(s1):,} rows", flush=True)
    return State(s1, s2, row0, b, fit_time), True


def crc_thresholds(s1, s2, y, w, alpha, beta):
    fr = y == 1
    leg = ~fr
    tau1 = crc_tau1(s1[fr], beta, None if w is None else w[fr])
    sel = leg & (s1 >= tau1)
    w_total = float(leg.sum() if w is None else w[leg].sum())
    tau2 = crc_tau2(s2[sel], alpha, None if w is None else w[sel], w_total=w_total)
    return tau1, tau2


def recalibrate(p, st, g_lo, t, alpha, beta, rho=None):
    """CRC on labelled rows of the active models: batches [g_lo, s0+t-1]. rho=None -> unweighted, else w = rho**age."""
    r0, r1 = int(p.bstart[g_lo]), int(p.bstart[p.s0 + t])
    sl = slice(r0 - st.row0, r1 - st.row0)
    w = None if rho is None else rho ** ((p.s0 + t - 1) - p.g[r0:r1])
    tau1, tau2 = crc_thresholds(st.s1[sl], st.s2[sl], p.y[r0:r1], w, alpha, beta)
    return tau1, tau2, st.s1[sl]


def simulate(p, policy, seed, rho):
    cfg = p.cfg
    alpha, beta = cfg["design"]["alpha"]["main"], cfg["design"]["beta"]["main"]
    ca = cfg["design"]["cost_alert"]["main"]
    dr = cfg["design"]["drift"]
    t_start = time.perf_counter()
    st, _ = get_state(p, 0, p.Lt, p.s0, seed)
    init_fit = st.fit_time
    extra_fit, recal_time, monitor_time = 0.0, 0.0, 0.0
    tau1, tau2, ref = recalibrate(p, st, p.Lt, 0, alpha, beta, None)
    mon = DriftMonitor(dr["ks_p_threshold"], dr["ks_sample_size"], dr["adwin_delta"], seed)
    use_mon = policy in ("P1", "P4")
    recs, dec = [], {}
    n_recal = n_retrain = 0
    armed, t_recal, low = False, None, 0
    baseline = None
    fired_log = []

    def batch_recall(t):
        a_, e_, yb = dec[t]
        return (a_ & (yb == 1)).sum() / max(1, (yb == 1).sum()), int((yb == 1).sum())

    for t in range(p.T):
        g = p.s0 + t
        r0, r1 = int(p.bstart[g]), int(p.bstart[g + 1])
        o0, o1 = r0 - st.row0, r1 - st.row0
        s1, s2, yb, ab = st.s1[o0:o1], st.s2[o0:o1], p.y[r0:r1], p.amount[r0:r1]
        esc = s1 >= tau1
        alert = esc & (s2 >= tau2)
        dec[t] = (alert, esc, yb)
        pf = np.where(esc, s2, s1)
        tp = int((alert & (yb == 1)).sum()); fp = int((alert & (yb == 0)).sum())
        nf, nl = int((yb == 1).sum()), int((yb == 0).sum())
        rec = dict(dataset=p.key, policy=policy, seed=seed, rho=rho, batch=t, global_batch=g, n=len(yb), n_fraud=nf, tp=tp, fp=fp,
                   recall=tp / nf if nf else np.nan, far=fp / nl if nl else np.nan,
                   auprc=float(average_precision_score(yb, pf)) if nf else np.nan,
                   alerts=int(alert.sum()), escalation_rate=float(esc.mean()),
                   cost=float(ab[(yb == 1) & ~alert].sum() + ca * alert.sum()), fraud_amount=float(ab[yb == 1].sum()),
                   tau1=tau1, tau2=tau2, ks_p=np.nan, fired_ks=False, fired_fa=False, fired_miss=False,
                   recalibrated=False, retrained=False)
        # ---- end of batch t: actions for the next batch
        fired = False
        if use_mon:
            q = time.perf_counter()
            rec["ks_p"], rec["fired_ks"] = mon.ks(s1, ref)
            if t >= 1:
                pa, pe, py = dec[t - 1]
                rec["fired_fa"], rec["fired_miss"] = mon.update_labelled(pa[py == 0], (~pe)[py == 1])
            monitor_time += time.perf_counter() - q
            fired = rec["fired_ks"] or rec["fired_fa"] or rec["fired_miss"]
            if fired:
                fired_log.append(t)
        last = t == p.T - 1
        if baseline is None and t >= 7:                      # pooled recall of the first 7 stream batches (labelled by now)
            tp7 = sum((dec[b][0] & (dec[b][2] == 1)).sum() for b in range(7)); n7 = sum((dec[b][2] == 1).sum() for b in range(7))
            baseline = tp7 / max(1, n7)
        do_retrain = False
        if not last:
            if policy == "P2" and (t + 1) % p.period_recal == 0:
                q = time.perf_counter()
                tau1, tau2, ref = recalibrate(p, st, max(st.cal_g0, g + 1 - p.Lc), t + 1, alpha, beta, None)
                recal_time += time.perf_counter() - q; rec["recalibrated"] = True; n_recal += 1
            if policy == "P3" and (t + 1) % p.period_retrain == 0:
                do_retrain = True
            if policy == "P4":
                if fired:
                    q = time.perf_counter()
                    tau1, tau2, _ = recalibrate(p, st, st.cal_g0, t + 1, alpha, beta, rho)
                    _, _, ref = recalibrate(p, st, max(st.cal_g0, g + 1 - p.Lc), t + 1, alpha, beta, None)
                    recal_time += time.perf_counter() - q
                    rec["recalibrated"] = True; n_recal += 1; armed, t_recal, low = True, t, 0
                    mon.reset_adwin()
                if armed and baseline is not None and t >= 1 and (t - 1) >= t_recal + 1:
                    r_b, nf_b = batch_recall(t - 1)
                    if nf_b > 0:
                        low = low + 1 if r_b < 0.8 * baseline else 0
                    if low >= dr["retrain_consecutive_batches"]:
                        do_retrain = True
        if do_retrain:
            # labelled data end at batch t (stream index) minus one: train window, then calibration window
            c_g, b_g = g + 1, g + 1 - p.Lc
            a_g = b_g - p.Lt
            q = time.perf_counter()
            st, fitted = get_state(p, a_g, b_g, c_g, seed)
            extra_fit += st.fit_time
            tau1, tau2, ref = recalibrate(p, st, b_g, t + 1, alpha, beta, rho if policy == "P4" else None)
            recal_time += max(0.0, time.perf_counter() - q - (st.fit_time if fitted else 0.0)) if fitted else \
                time.perf_counter() - q   # fit time is counted in retrain_fit_s; scoring/CRC time here
            rec["retrained"] = True; n_retrain += 1
            if policy == "P4":
                armed, low = False, 0
                mon.reset_adwin()
        recs.append(rec)

    b = pd.DataFrame(recs)
    # ---- summary
    tot = dict(dataset=p.key, policy=policy, seed=seed, rho=rho, n_batches=p.T, n_recalibrations=n_recal, n_retrainings=n_retrain,
               total_tp=int(b.tp.sum()), total_fp=int(b.fp.sum()), total_fraud=int(b.n_fraud.sum()), total_legit=int((b.n - b.n_fraud).sum()),
               total_alerts=int(b.alerts.sum()), total_cost=float(b.cost.sum()),
               recall=float(b.tp.sum() / max(1, b.n_fraud.sum())), far=float(b.fp.sum() / max(1, (b.n - b.n_fraud).sum())),
               savings=float(1 - b.cost.sum() / b.fraud_amount.sum()), mean_escalation_rate=float(np.average(b.escalation_rate, weights=b.n)),
               mean_batch_auprc=float(b.auprc.mean()),
               init_fit_s=init_fit, retrain_fit_s=extra_fit, recal_s=recal_time, monitor_s=monitor_time,
               compute_total_s=init_fit + extra_fit + recal_time + monitor_time)
    prec = tot["total_tp"] / max(1, tot["total_tp"] + tot["total_fp"])
    tot["precision"] = prec
    if p.drift_batch is not None:
        d = p.drift_batch
        sig = b[(b.fired_ks | b.fired_fa | b.fired_miss)].batch.tolist() if use_mon else []
        tot["first_signal_batch_at_or_after_drift"] = next((x for x in sig if x >= d), np.nan)
        tot["detection_delay_batches"] = tot["first_signal_batch_at_or_after_drift"] - d if sig and not np.isnan(tot["first_signal_batch_at_or_after_drift"]) else np.nan
        tot["signals_before_drift"] = int(sum(1 for x in sig if x < d))
        pre = b[b.batch < d]
        pre_recall = pre.tp.sum() / max(1, pre.n_fraud.sum())
        tot["pre_drift_recall"] = float(pre_recall)
        for name, mult in (("strict", 1.0), ("tolerant", 1.5)):
            rtime = np.nan
            for x in range(d, p.T - 2):
                w3 = b[(b.batch >= x) & (b.batch < x + 3)]
                if (w3.far <= mult * alpha).all() and (w3.recall >= 0.9 * pre_recall).all():
                    rtime = x - d
                    break
            tot[f"recovery_batches_{name}"] = rtime
        post = b[b.batch >= d]
        tot["post_drift_recall"] = float(post.tp.sum() / max(1, post.n_fraud.sum()))
        tot["post_drift_far"] = float(post.fp.sum() / max(1, (post.n - post.n_fraud).sum()))
    tot["wall_s"] = time.perf_counter() - t_start
    return b, tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=list(SPEC))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--policies", nargs="+", default=["P1", "P2", "P3", "P4"])
    ap.add_argument("--rho", type=float, default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    cfg = load_settings()
    rho = a.rho if a.rho is not None else cfg["design"]["rho"]["main"]
    p = prepare(a.dataset, cfg)
    print(f"Dataset {a.dataset}: {p.G} batches, train {p.Lt}, calibration {p.Lc}, stream {p.T} (drift batch {p.drift_batch}), rho {rho}", flush=True)
    bpath, spath = OUT / f"stream_{a.dataset}{a.tag}_batches.csv", OUT / f"stream_{a.dataset}{a.tag}_summary.csv"
    batches = pd.read_csv(bpath) if bpath.exists() else pd.DataFrame()
    summ = pd.read_csv(spath) if spath.exists() else pd.DataFrame()
    done = {(r.policy, r.seed) for r in summ.itertuples()} if len(summ) else set()
    for seed in a.seeds:
        for pol in a.policies:
            if (pol, seed) in done:
                continue
            b, tot = simulate(p, pol, seed, rho)
            batches = pd.concat([batches, b], ignore_index=True)
            summ = pd.concat([summ, pd.DataFrame([tot])], ignore_index=True)
            batches.to_csv(bpath, index=False); summ.to_csv(spath, index=False)
            print(f"{a.dataset} seed {seed} {pol}: recall {tot['recall']:.3f} FAR {tot['far']:.4f} savings {tot['savings']:.3f} "
                  f"recal {tot['n_recalibrations']} retrain {tot['n_retrainings']} delay {tot.get('detection_delay_batches')} "
                  f"compute {tot['compute_total_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
