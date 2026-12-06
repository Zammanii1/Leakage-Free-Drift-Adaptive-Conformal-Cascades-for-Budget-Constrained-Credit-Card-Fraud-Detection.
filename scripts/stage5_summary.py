import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
O="results/drift/"
for D in ("C","A"):
    b=pd.read_csv(O+f"stream_{D}_batches.csv"); s=pd.read_csv(O+f"stream_{D}_summary.csv")
    cols=["recall","far","savings","n_recalibrations","n_retrainings","detection_delay_batches","recovery_batches_strict","recovery_batches_tolerant","compute_total_s"]
    cols=[c for c in cols if c in s]
    g=s.groupby("policy")[["recall","far","savings","n_recalibrations","n_retrainings","compute_total_s"]].agg(["mean","std"]).round(4)
    g.to_csv(O+f"stream_{D}_policy_table.csv"); print(D, "seeds", sorted(s.seed.unique())); print(g.to_string())
    bb=b[b.seed==0]
    fig,ax=plt.subplots(3,1,figsize=(10,9),sharex=True)
    for pol,c in zip(["P1","P2","P3","P4"],["#888","#1f77b4","#2ca02c","#d62728"]):
        x=bb[bb.policy==pol].set_index("batch")
        w=7 if D=="C" else 3
        ax[0].plot(x.recall.rolling(w,min_periods=1).mean(),c=c,label=pol)
        ax[1].plot(x.far.rolling(w,min_periods=1).mean(),c=c)
        ax[2].plot(x.auprc.rolling(w,min_periods=1).mean(),c=c)
        for t in x.index[x.recalibrated]: ax[1].axvline(t,c=c,alpha=.08)
        for t in x.index[x.retrained]: ax[1].axvline(t,c=c,ls="--",alpha=.8)
    ax[1].axhline(0.005,c="k",ls=":")
    if D=="C":
        for a in ax: a.axvline(29,c="orange",lw=2)
    ax[0].set_ylabel("recall (rolling)"); ax[1].set_ylabel("false-alert rate"); ax[2].set_ylabel("AUPRC (rolling)"); ax[2].set_xlabel("stream batch")
    ax[0].legend(); fig.suptitle(f"Dataset {D}, seed 0 (orange = drift, dotted = alpha, dashed = retraining, faint = recalibration)")
    fig.tight_layout(); fig.savefig(O+f"stream_{D}_plot.png",dpi=130)
