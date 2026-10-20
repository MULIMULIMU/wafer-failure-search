"""R1: robustness curves for every model, aggregated over model seeds, and the leave-one-out matrix.

  python robustness_v4.py --tag r1 --variants svm,cnn,cnn_m1,cnn_m2,cnn_aug_all,...

For each model, perturbation type and level (feasibility.SWEEPS) on the test-lot evaluation set
(150 per class): macro-F1, escape rate (defect -> none), misclassification rate
(defect -> other defect) and overkill rate (none -> defect).
Model seeds are folded into families by dropping the _m<k> suffix; tables give mean and std.
Outputs: results/robustness_v4/<tag>_rows.csv, <tag>_family.csv, <tag>_loo_matrix.csv, <tag>.png
"""
import argparse
import re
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
from feasibility import SWEEPS, perturb_all
from robustness_grid import eval_set
from runlog import RunConfig
from wafer import CLASSES, ROOT

OUT = ROOT / "results" / "robustness_v4"
NONE = wafer.CLASS_TO_ID["none"]
# one representative level per perturbation type, for the leave-one-out matrix
PROBE = {"p_add": 0.1, "p_drop": 0.3, "coarsen": 2, "occl_remove": 0.2, "occl_pass": 0.2}
HELD_OUT = {"no_noise": "p_add", "no_drop": "p_drop", "no_coarsen": "coarsen", "no_occl": "occl"}


def family(name):
    return re.sub(r"_m\d+(?=$|_)", "", name)


def rates(y, pred):
    defect = y != NONE
    return {
        "macro_f1": f1_score(y, pred, average="macro"),
        "escape_rate": float(((pred == NONE) & defect).sum() / max(defect.sum(), 1)),
        "misclass_rate": float(((pred != NONE) & (pred != y) & defect).sum() / max(defect.sum(), 1)),
        "overkill_rate": float(((pred != NONE) & ~defect).sum() / max((~defect).sum(), 1)),
    }


def loo_matrix(fam):
    """Change in macro-F1 against the baseline family, at one level per perturbation type."""
    base = fam[fam["family"] == "cnn"].set_index(["knob", "level"])["macro_f1_mean"]
    rows = []
    for f, g in fam.groupby("family"):
        if not f.startswith("cnn_aug"):
            continue
        g = g.set_index(["knob", "level"])
        row = {"family": f, "held_out": HELD_OUT.get(f.replace("cnn_aug_", ""), "-")}
        for knob, level in PROBE.items():
            row[f"{knob}@{level}"] = g.loc[(knob, level), "macro_f1_mean"] - base.loc[(knob, level)]
        row["clean"] = g.loc[("p_add", 0), "macro_f1_mean"] - base.loc[("p_add", 0)]
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", required=True)
    ap.add_argument("--per-class", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="r1")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rc = RunConfig(OUT / f"{args.tag}_run_config.json", args)

    maps, y, idx = eval_set(args.per_class, args.seed)
    centers = np.random.default_rng(args.seed).uniform(0, 360, size=len(maps))
    perturbed = {(k, lv): perturb_all(maps, k, lv, centers) for k, levels in SWEEPS.items() for lv in levels}
    rows = []
    for clf in get_classifiers(args.variants.split(","), args.seed):
        for (knob, level), pert in perturbed.items():
            pred = clf.proba(pert).argmax(1)
            per_class = f1_score(y, pred, labels=range(len(CLASSES)), average=None, zero_division=0)
            rows.append({"model": clf.name, "family": family(clf.name), "knob": knob, "level": level,
                         **rates(y, pred), **{f"f1_{c}": v for c, v in zip(CLASSES, per_class)}})
        print(f"{clf.name} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"{args.tag}_rows.csv", index=False)

    metrics = ["macro_f1", "escape_rate", "misclass_rate", "overkill_rate"] + [f"f1_{c}" for c in CLASSES]
    fam = df.groupby(["family", "knob", "level"], sort=False)[metrics].agg(["mean", "std", "count"])
    fam.columns = [f"{a}_{b}" for a, b in fam.columns]
    fam = fam.reset_index()
    fam.to_csv(OUT / f"{args.tag}_family.csv", index=False)
    if "cnn" in set(fam["family"]):
        m = loo_matrix(fam)
        m.to_csv(OUT / f"{args.tag}_loo_matrix.csv", index=False)
        print(m.round(3).to_string(index=False))

    fig, axes = plt.subplots(1, len(SWEEPS), figsize=(4 * len(SWEEPS), 3.8), sharey=True)
    for ax, knob in zip(axes, SWEEPS):
        for f, g in fam[fam["knob"] == knob].groupby("family", sort=False):
            ls = "--" if f.startswith("svm") else (":" if "_cc" in f else "-")
            ax.errorbar(g["level"], g["macro_f1_mean"], yerr=g["macro_f1_std"].fillna(0), fmt=ls, marker="o",
                        capsize=2, label=f)
        ax.set_title(knob)
        ax.set_xlabel("level")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("macro-F1, mean over model seeds")
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / f"{args.tag}.png", dpi=130)
    rc.save(eval_wafers=[int(i) for i in idx], outputs=[f"{args.tag}_{s}" for s in ("rows.csv", "family.csv", "loo_matrix.csv")])
    print(f"saved to {OUT}")


if __name__ == "__main__":
    main()
