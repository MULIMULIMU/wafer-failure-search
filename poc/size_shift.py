"""A shift that is in the data: wafers with a coarser die grid, tested as they are.

  python size_shift.py --models cnn_ge1000,cnn_aug_all_ge1000,...,cnn,cnn_aug_all [--large 1000] [--small 600]

The perturbation "lower resolution" stands for a test with fewer measurement sites. WM-811K holds
products with very different die counts, so the same question can be asked without a synthetic
perturbation: wafers are grouped by their number of dies into large (>= --large), medium and
small (< --small); no lot holds wafers of two groups. Models named ..._ge<N> were trained on the
large wafers of the train lots only (train_robust.py --min-dies N) and are tested, unperturbed, on
  large   the large wafers of the test lots (in distribution),
  medium  every medium wafer, } scope "all lots": none of them was used in training
  small   every small wafer,  }
and, as a check, on the large test wafers with the synthetic perturbation (coarsen 2).
Models trained on all sizes have seen the medium and small wafers of the train lots, so every
model is also reported on the medium and small wafers of the test lots alone (scope "test lots"):
there the two kinds of model can be compared on the same wafers.

Macro-F1 is over the classes with at least --min-class wafers in each of the three groups (a
product with few dies has almost no Donut wafers); the F1 of every class is listed as well.
A wafer size is not only a resolution: products also differ in which defects they show.
Outputs: results/analysis/size_shift.csv (one row per model, group, scope and condition) and
size_shift_family.csv (mean and std over model seeds)
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts run with python -I

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score

import wafer
from classifiers import get_classifiers
from runlog import RunConfig
from wafer import CLASSES, ROOT

OUT = ROOT / "results" / "analysis"
NONE = wafer.CLASS_TO_ID["none"]
GROUPS = ("large", "medium", "small")


def family(name):
    return re.sub(r"_m\d+(?=$|_)", "", name)


def size_group(n_die, small=600, large=1000):
    """large / medium / small by the number of dies on the wafer."""
    n_die = np.asarray(n_die)
    return np.where(n_die >= large, "large", np.where(n_die < small, "small", "medium"))


def large_only(name):
    """Was the model trained on large wafers only (train_robust.py --min-dies)?"""
    return re.search(r"_ge\d+(?=$|_)", name) is not None


def common_classes(labels_by_group, min_wafers=30):
    """The classes with at least min_wafers wafers in every group."""
    counts = [np.bincount(y, minlength=len(CLASSES)) for y in labels_by_group]
    return [c for c in range(len(CLASSES)) if all(n[c] >= min_wafers for n in counts)]


def metrics(y, pred, classes):
    defect = y != NONE
    per_class = f1_score(y, pred, labels=range(len(CLASSES)), average=None, zero_division=0)
    return {"wafers": len(y), "macro_f1": float(per_class[classes].mean()), "accuracy": float((pred == y).mean()),
            "escape_rate": float(((pred == NONE) & defect).sum() / max(defect.sum(), 1)),
            "misclass_rate": float(((pred != NONE) & (pred != y) & defect).sum() / max(defect.sum(), 1)),
            "overkill_rate": float(((pred != NONE) & ~defect).sum() / max((~defect).sum(), 1)),
            **{f"f1_{c}": float(v) for c, v in zip(CLASSES, per_class)}}


def evaluation_rows(group, in_test_lots, name):
    """(group, scope, row mask) for one model: the large wafers of the test lots; the medium and
    small wafers of the test lots; and for a model trained on large wafers only, all of them."""
    out = [("large", "test lots", (group == "large") & in_test_lots)]
    for g in ("medium", "small"):
        out.append((g, "test lots", (group == g) & in_test_lots))
        if large_only(name):
            out.append((g, "all lots", group == g))
    return out


def _inputs(maps):
    return np.stack(Parallel(n_jobs=-1, batch_size=256)(delayed(wafer.cnn_input)(m) for m in maps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="CNN models, comma-separated")
    ap.add_argument("--seed", type=int, default=0, help="data split seed")
    ap.add_argument("--large", type=int, default=1000, help="a large wafer has at least this many dies")
    ap.add_argument("--small", type=int, default=600, help="a small wafer has fewer dies than this")
    ap.add_argument("--min-class", type=int, default=30, help="wafers a class needs in every group to count in macro-F1")
    ap.add_argument("--name", default="size_shift")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rc = RunConfig(OUT / f"run_config_{args.name}.json", args)

    maps, meta = wafer.load_processed()
    split = pd.read_csv(wafer.PROCESSED / f"split_seed{args.seed}.csv")
    group = size_group(meta["n_die"], args.small, args.large)
    in_test_lots = (split["split"] == "test").to_numpy()
    # every wafer a row can ask for: the large ones of the test lots, all medium and small ones
    rows = np.flatnonzero(split["used"].to_numpy() & ((group != "large") | in_test_lots))
    y, group, in_test_lots = meta["y"].to_numpy()[rows], group[rows], in_test_lots[rows]
    classes = common_classes([y[(group == "large")], y[group == "medium"], y[group == "small"]], args.min_class)
    print(f"wafers: { {g: int((group == g).sum()) for g in GROUPS} }; macro-F1 over {[CLASSES[c] for c in classes]}", flush=True)
    X = _inputs([maps[i] for i in rows])
    big = group == "large"
    X_coarse = _inputs([wafer.coarsen(maps[i], 2) for i in rows[big]])

    out = []
    for clf in get_classifiers(args.models.split(","), args.seed):
        pred = clf.logits(X=X).argmax(1)
        base = {"model": clf.name, "family": family(clf.name), "trained_on": "large wafers" if large_only(clf.name) else "all sizes"}
        for g, scope, mask in evaluation_rows(group, in_test_lots, clf.name):
            out.append({**base, "group": g, "scope": scope, "condition": "as they are", **metrics(y[mask], pred[mask], classes)})
        out.append({**base, "group": "large", "scope": "test lots", "condition": "coarsen 2",
                    **metrics(y[big], clf.logits(X=X_coarse).argmax(1), classes)})
        print(f"{clf.name} done", flush=True)
    t = pd.DataFrame(out)
    t.to_csv(OUT / f"{args.name}.csv", index=False)
    keys = ["family", "trained_on", "group", "scope", "condition"]
    num = [c for c in t.columns if c not in keys + ["model", "wafers"]]
    fam = t.groupby(keys, sort=False)[num].agg(["mean", "std"])
    fam.columns = [f"{a}_{b}" for a, b in fam.columns]
    fam.insert(0, "model_seeds", t.groupby(keys, sort=False).size())
    fam.insert(1, "wafers", t.groupby(keys, sort=False)["wafers"].first())
    fam = fam.reset_index()
    fam.to_csv(OUT / f"{args.name}_family.csv", index=False)
    rc.save(wafers=int(len(rows)), macro_f1_classes=[CLASSES[c] for c in classes], outputs=[f"{args.name}.csv", f"{args.name}_family.csv"])
    pd.set_option("display.width", 250)
    show = keys + ["model_seeds", "wafers", "macro_f1_mean", "macro_f1_std", "escape_rate_mean", "overkill_rate_mean"]
    print(fam[show].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
