"""Dataset B: build one fold's feature matrix in its own process and save it, so the cascade process never holds the raw table.
Encoder and the 90%-missing rule are fitted on the fold's training window only (src/data/dataset_b.py).
Usage: python scripts/prepare_B_fold.py <fold>   -> data/processed/B_fold<k>/{X,y,t,amount}.npy and orig_rate.txt"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.config import load_settings
from src.data.dataset_b import load_B, fit_B, transform_B
from src.splits.blocks import block_edges, forward_chaining_folds
fold = int(sys.argv[1]); cfg = load_settings()
df = load_B(cfg)
t = df.TransactionDT.to_numpy().copy(); y = df.isFraud.to_numpy().astype(np.int64).copy(); amount = df.TransactionAmt.to_numpy().astype(float)
f = [f for f in forward_chaining_folds(block_edges(t, cfg["protocol"]["n_blocks"]), cfg["protocol"]["folds"]) if f.fold == fold][0]
enc = fit_B(df, f.train_idx)
X = transform_B(df, enc)
out = ROOT / "data" / "processed" / f"B_fold{fold}"; out.mkdir(parents=True, exist_ok=True)
np.save(out / "X.npy", X); np.save(out / "y.npy", y); np.save(out / "t.npy", t); np.save(out / "amount.npy", amount)
(out / "orig_rate.txt").write_text(repr(float(y.mean())))
print("fold", fold, X.shape, "features kept", X.shape[1], "dropped", len(enc["dropped"]))
