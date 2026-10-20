"""Convert WM-811K (LSWMD.pkl inside the Kaggle zip) into a compact, pickle-free format.

Run scan_pickle.py on the zip first; only run this once the scan shows nothing
but numpy / pandas / builtins globals.

Output (data/processed/):
  wm811k_labeled.npz  maps_flat (uint8), shapes (N, 2), offsets (N + 1)
  wm811k_labeled.csv  one row per labeled wafer: id, lot, wafer index, die size,
                      label, original train/test tag, height, width, fail count, yield
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_ZIP = ROOT / "data" / "raw" / "wm811k.zip"
OUT_DIR = ROOT / "data" / "processed"


def unwrap(value):
    """failureType / trianTestLabel are stored as nested arrays like [['Center']] or []."""
    arr = np.asarray(value, dtype=object).ravel()
    return str(arr[0]) if arr.size else ""


def main():
    t0 = time.time()
    df = pd.read_pickle(RAW_ZIP, compression={"method": "zip"})
    print(f"loaded {len(df):,} rows in {time.time() - t0:.0f}s; columns: {list(df.columns)}")

    df["label"] = df["failureType"].map(unwrap)
    df["split_orig"] = df["trianTestLabel"].map(unwrap)
    print("label counts (all rows):")
    print(df["label"].replace("", "<unlabeled>").value_counts().to_string())

    lab = df[df["label"] != ""].reset_index(drop=True)
    maps = [np.asarray(m, dtype=np.uint8) for m in lab["waferMap"]]
    shapes = np.array([m.shape for m in maps], dtype=np.int32)
    offsets = np.concatenate([[0], np.cumsum(shapes[:, 0] * shapes[:, 1])]).astype(np.int64)
    maps_flat = np.concatenate([m.ravel() for m in maps])

    n_fail = np.array([(m == 2).sum() for m in maps])
    n_die = np.array([(m > 0).sum() for m in maps])
    meta = pd.DataFrame({
        "id": np.arange(len(lab)),
        "lot": lab["lotName"].astype(str),
        "wafer_index": lab["waferIndex"].astype(float).astype(int),
        "die_size": lab["dieSize"].astype(float).astype(int),
        "label": lab["label"],
        "split_orig": lab["split_orig"],
        "h": shapes[:, 0],
        "w": shapes[:, 1],
        "n_fail": n_fail,
        "n_die": n_die,
        "yield": 1 - n_fail / np.maximum(n_die, 1),
    })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_DIR / "wm811k_labeled.npz", maps_flat=maps_flat, shapes=shapes, offsets=offsets)
    meta.to_csv(OUT_DIR / "wm811k_labeled.csv", index=False)
    print(f"saved {len(meta):,} labeled wafers to {OUT_DIR} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
