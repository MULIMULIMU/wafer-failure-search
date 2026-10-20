"""Feasibility check for the "fix" step (find failures -> fix -> search again).

  python feasibility.py pick_k
      choose the connected-component denoising size k on the VALIDATION lots (not the test set)
  python feasibility.py robust --variants cnn,cnn_aug_all,cnn_aug_no_occl,cnn_cc2,svm,svm_cc2
      robustness curves of each variant on the same test-lot evaluation set as robustness_grid.py

Outputs go to results/feasibility/.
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
from sklearn.metrics import f1_score

import wafer
from classifiers import get_classifiers
from robustness_grid import eval_set
from wafer import CLASSES, ROOT

OUT = ROOT / "results" / "feasibility"
SWEEPS = {
    "p_add": [0, 0.02, 0.05, 0.1],
    "p_drop": [0, 0.1, 0.2, 0.3],
    "coarsen": [1, 2, 3],
    "occl_remove": [0, 0.1, 0.2, 0.3],
    "occl_pass": [0, 0.1, 0.2, 0.3],
}


def perturb_all(maps, knob, level, centers):
    out = []
    for i, m in enumerate(maps):
        if knob.startswith("occl"):
            p = {"occl_width": level, "occl_center": centers[i], "occl_mode": knob.split("_")[1]}
        else:
            p = {knob: level}
        out.append(wafer.apply(m, p, seed=i))
    return out


def val_set(seed, per_class=150):
    maps, meta = wafer.load_processed()
    split = pd.read_csv(wafer.PROCESSED / f"split_seed{seed}.csv")
    rng = np.random.default_rng(seed + 5)
    idx = []
    for c in CLASSES:
        pool = split.index[(split["split"] == "val") & split["used"] & (split["label"] == c)].to_numpy()
        idx.extend(rng.choice(pool, size=min(per_class, len(pool)), replace=False))
    idx = np.array(sorted(idx))
    return [maps[i] for i in idx], meta["y"].to_numpy()[idx]


def pick_k(args):
    maps, y = val_set(args.seed)
    noisy = [wafer.add_noise(m, p_add=0.05, rng=np.random.default_rng(i)) for i, m in enumerate(maps)]
    rows = []
    for k in [1, 2, 3, 4, 6]:
        for clf in get_classifiers(["cnn", "svm"], args.seed):
            for name, data in [("clean", maps), ("p_add 0.05", noisy)]:
                pred = clf.proba([wafer.remove_small_clusters(m, k) for m in data]).argmax(1)
                rows.append({"k": k, "model": clf.name, "data": name, "macro_f1": f1_score(y, pred, average="macro")})
                print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"pick_k_seed{args.seed}.csv", index=False)
    table = df.pivot_table(index="k", columns=["model", "data"], values="macro_f1")
    table[("mean", "")] = table.mean(axis=1)
    print(table.round(3).to_string())
    print(f"chosen k (best mean over models and data): {table[('mean', '')].idxmax()}")


def robust(args):
    maps, y, _ = eval_set(args.per_class, args.seed)
    centers = np.random.default_rng(args.seed).uniform(0, 360, size=len(maps))
    rows = []
    for clf in get_classifiers(args.variants.split(","), args.seed):
        for knob, levels in SWEEPS.items():
            for level in levels:
                pred = clf.proba(perturb_all(maps, knob, level, centers)).argmax(1)
                per_class = f1_score(y, pred, labels=range(len(CLASSES)), average=None, zero_division=0)
                row = {"variant": clf.name, "knob": knob, "level": level,
                       "macro_f1": f1_score(y, pred, average="macro"),
                       "escape_rate": float(((pred == wafer.CLASS_TO_ID["none"]) & (y != wafer.CLASS_TO_ID["none"])).sum()
                                            / max((y != wafer.CLASS_TO_ID["none"]).sum(), 1))}
                row.update({f"f1_{c}": v for c, v in zip(CLASSES, per_class)})
                rows.append(row)
                print(f"{clf.name:16s} {knob:12s} {level:<5} macro-F1 {row['macro_f1']:.3f} escape {row['escape_rate']:.3f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"robust_seed{args.seed}.csv", index=False)

    fig, axes = plt.subplots(1, len(SWEEPS), figsize=(4 * len(SWEEPS), 3.6), sharey=True)
    for ax, knob in zip(axes, SWEEPS):
        for variant, g in df[df["knob"] == knob].groupby("variant", sort=False):
            ls = ":" if "_cc" in variant else ("--" if variant.startswith("svm") else "-")
            ax.plot(g["level"], g["macro_f1"], ls, marker="o", label=variant)
        ax.set_title(knob)
        ax.set_xlabel("level")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("macro-F1 (test lots)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / f"robust_seed{args.seed}.png", dpi=130)
    print(f"saved to {OUT}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pk = sub.add_parser("pick_k")
    pk.add_argument("--seed", type=int, default=0)
    rb = sub.add_parser("robust")
    rb.add_argument("--seed", type=int, default=0)
    rb.add_argument("--per-class", type=int, default=150)
    rb.add_argument("--variants", default="cnn,cnn_aug_all,cnn_aug_no_occl,svm")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pick_k(args) if args.cmd == "pick_k" else robust(args)


if __name__ == "__main__":
    main()
