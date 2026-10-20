"""Proof of concept, step 2: one-knob-at-a-time robustness curves for both baselines,
plus a 3x3 median-filter denoiser applied after the injected noise.

Evaluation set: up to --per-class wafers of each class from the test lots.
Outputs: results/robustness/grid_seed{seed}.csv and .png
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts run with python -I

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage
from sklearn.metrics import f1_score

import wafer
from classifiers import load_all
from wafer import CLASSES, ROOT

OUT = ROOT / "results" / "robustness"

SWEEPS = {
    "p_add": [0, 0.01, 0.02, 0.05, 0.1],
    "p_drop": [0, 0.1, 0.2, 0.3, 0.5],
    "coarsen": [1, 2, 3, 4],
    "angle": [0, 15, 45, 90, 135, 180],
    "occl_width": [0, 0.05, 0.1, 0.2, 0.3],       # sector cut out of the map
    "occl_width_pass": [0, 0.05, 0.1, 0.2, 0.3],  # v3: failing dies in the sector read as passing
}


def median_denoise(m):
    fails = ndimage.median_filter((m == 2).astype(np.uint8), size=3)
    out = np.where(m > 0, 1, 0).astype(m.dtype)
    out[(m > 0) & (fails > 0)] = 2
    return out


def eval_set(per_class, seed):
    maps, meta = wafer.load_processed()
    split = pd.read_csv(wafer.PROCESSED / f"split_seed{seed}.csv")
    rng = np.random.default_rng(seed + 1)
    idx = []
    for c in CLASSES:
        pool = split.index[(split["split"] == "test") & split["used"] & (split["label"] == c)].to_numpy()
        idx.extend(rng.choice(pool, size=min(per_class, len(pool)), replace=False))
    idx = np.array(sorted(idx))
    return [maps[i] for i in idx], meta["y"].to_numpy()[idx], idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-class", type=int, default=150)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    maps, y, idx = eval_set(args.per_class, args.seed)
    rng = np.random.default_rng(args.seed)
    occl_centers = rng.uniform(0, 360, size=len(maps))
    print(f"evaluation set: {len(maps)} wafers")

    rows = []
    for clf in load_all(args.seed):
        for knob, levels in SWEEPS.items():
            for level in levels:
                variants = {"raw": []}
                for i, m in enumerate(maps):
                    params = {knob: level}
                    if knob.startswith("occl_width"):
                        params = {"occl_width": level, "occl_center": occl_centers[i],
                                  "occl_mode": "pass" if knob.endswith("pass") else "remove"}
                    variants["raw"].append(wafer.apply(m, params, seed=i))
                if knob == "p_add":
                    variants["median3"] = [median_denoise(p) for p in variants["raw"]]
                for name, pert in variants.items():
                    pred = clf.proba(pert).argmax(1)
                    per_class = f1_score(y, pred, labels=range(len(CLASSES)), average=None, zero_division=0)
                    row = {"model": clf.name, "knob": knob, "level": level, "denoise": name,
                           "macro_f1": f1_score(y, pred, average="macro"), "accuracy": float((pred == y).mean())}
                    row.update({f"f1_{c}": v for c, v in zip(CLASSES, per_class)})
                    rows.append(row)
                    print(f"{clf.name:4s} {knob:10s} {level:<6} {name:8s} macro-F1 {row['macro_f1']:.3f}")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"grid_seed{args.seed}.csv", index=False)

    colors = {"cnn": "#1f77b4", "svm": "#ff7f0e"}
    fig, axes = plt.subplots(1, len(SWEEPS), figsize=(4 * len(SWEEPS), 3.4), sharey=True)
    for ax, knob in zip(axes, SWEEPS):
        for (model, denoise), g in df[df["knob"] == knob].groupby(["model", "denoise"]):
            style = "--" if denoise != "raw" else "-"
            ax.plot(g["level"], g["macro_f1"], style, marker="o", color=colors[model],
                    label=f"{model} + median filter" if denoise != "raw" else model)
        ax.set_title(knob)
        ax.set_xlabel("level")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("macro-F1")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / f"grid_seed{args.seed}.png", dpi=130)
    print(f"saved to {OUT}")


if __name__ == "__main__":
    main()
