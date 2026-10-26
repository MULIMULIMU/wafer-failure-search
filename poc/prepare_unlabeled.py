"""B3 data: the unlabeled WM-811K maps for masked-reconstruction pretraining.

A whole lot is left out when any of its labeled wafers is outside the training split
(validation, test, or excluded in split_seed<k>.csv), so pretraining never sees a lot the
classifiers are tuned or evaluated on. Maps get the same size filter as the labeled data
(train_baselines.py). The counts at each step are saved, since any number quoted later must be
the number actually kept.

Run scan_pickle.py on the zip first (see prepare_data.py).

  python prepare_unlabeled.py [--split-seed 0]
Output:
  data/processed/wm811k_unlabeled.npz  maps_flat (uint8), shapes (N, 2), offsets (N + 1)
  data/processed/wm811k_unlabeled.csv  one row per kept wafer: id, lot, wafer index, die size,
                                       height, width, fail count, die count
  results/b3/unlabeled_counts.json     counts before and after each filter (+ run_config)
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts run with python -I

import numpy as np
import pandas as pd

from prepare_data import OUT_DIR, load_raw, unwrap
from runlog import RunConfig
from wafer import ROOT

OUT = ROOT / "results" / "b3"


def held_out_lots(split):
    """Lots with at least one labeled wafer outside the training split."""
    return set(split.loc[split["split"] != "train", "lot"].astype(str))


def size_ok(die_size, h, w):
    """The labeled data's filter (train_baselines.py)."""
    return (die_size > 100) & (h >= 10) & (w >= 10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-seed", type=int, default=0)
    args = ap.parse_args()
    rc = RunConfig(OUT / "run_config_unlabeled.json", args)
    t0 = time.time()
    df = load_raw()
    print(f"loaded {len(df):,} rows in {time.time() - t0:.0f}s", flush=True)

    unl = df[df["failureType"].map(unwrap) == ""].reset_index(drop=True)
    lot = unl["lotName"].astype(str)
    split = pd.read_csv(OUT_DIR / f"split_seed{args.split_seed}.csv")
    held = held_out_lots(split)
    in_held = lot.isin(held).to_numpy()
    shapes = np.array([np.shape(m) for m in unl["waferMap"]], dtype=np.int32)
    die_size = unl["dieSize"].astype(float).astype(int).to_numpy()
    ok = size_ok(die_size, shapes[:, 0], shapes[:, 1])
    keep = ~in_held & ok

    counts = {
        "all_wafers": int(len(df)),
        "unlabeled_wafers": int(len(unl)),
        "unlabeled_lots": int(lot.nunique()),
        "held_out_lots_in_split": len(held),
        "excluded_by_lot": int(in_held.sum()),
        "excluded_lots": int(lot[in_held].nunique()),
        "excluded_by_size_filter": int((~in_held & ~ok).sum()),
        "kept_wafers": int(keep.sum()),
        "kept_lots": int(lot[keep].nunique()),
    }
    print(json.dumps(counts, indent=1), flush=True)

    kept = unl[keep].reset_index(drop=True)
    maps = [np.asarray(m, dtype=np.uint8) for m in kept["waferMap"]]
    shapes = shapes[keep]
    offsets = np.concatenate([[0], np.cumsum(shapes[:, 0] * shapes[:, 1])]).astype(np.int64)
    meta = pd.DataFrame({
        "id": np.arange(len(kept)),
        "lot": lot[keep].to_numpy(),
        "wafer_index": kept["waferIndex"].astype(float).astype(int),
        "die_size": die_size[keep],
        "h": shapes[:, 0],
        "w": shapes[:, 1],
        "n_fail": [int((m == 2).sum()) for m in maps],
        "n_die": [int((m > 0).sum()) for m in maps],
    })
    np.savez_compressed(OUT_DIR / "wm811k_unlabeled.npz", maps_flat=np.concatenate([m.ravel() for m in maps]),
                        shapes=shapes, offsets=offsets)
    meta.to_csv(OUT_DIR / "wm811k_unlabeled.csv", index=False)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "unlabeled_counts.json").write_text(json.dumps(counts, indent=1))
    rc.save(counts=counts, outputs=["data/processed/wm811k_unlabeled.npz", "data/processed/wm811k_unlabeled.csv"])
    print(f"saved {len(meta):,} unlabeled wafers in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
