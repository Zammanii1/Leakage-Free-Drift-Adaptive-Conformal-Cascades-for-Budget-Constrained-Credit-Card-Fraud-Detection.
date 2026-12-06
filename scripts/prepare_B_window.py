"""Dataset B stream: build the feature matrix for one training window in its own process (memory).
Encoder and the 90%-missing rule are fitted on rows [a_row, b_row) only (the window's training rows); the matrix covers rows a_row..end.
Usage: python scripts/prepare_B_window.py a_row b_row out_dir"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.config import load_settings
from src.data.dataset_b import load_B, fit_B, transform_B
a_row, b_row, out = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
df = load_B(load_settings())
enc = fit_B(df, np.arange(a_row, b_row))
X = transform_B(df, enc, np.arange(a_row, len(df)))
out.mkdir(parents=True, exist_ok=True)
np.save(out / "X.npy", X)
print("window", a_row, b_row, X.shape, "kept", len(enc["features"]), "dropped", len(enc["dropped"]))
