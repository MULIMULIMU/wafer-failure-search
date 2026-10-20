"""Second fix round: send uncertain maps to a person instead of classifying them.

  python abstain.py pick --models cnn,cnn_aug_all --coverage 90
      threshold on the top class probability that leaves `coverage`% of the clean VALIDATION
      set (class-balanced, 150 per class) to automatic classification -> results/training/gates.json
  python abstain.py curves --models cnn,cnn_aug_all
      on the test-lot evaluation set, for every perturbation setting and every gate threshold:
      coverage, escape rate among the automatically classified defect wafers, and the same rate
      without a gate. Random deferral at equal coverage leaves the escape rate unchanged in
      expectation, so the no-gate rate is the comparison for "gate vs random deferral".
      -> results/abstain/curves.csv and .png
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts run with python -I

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import wafer
from classifiers import GATES, get_classifiers
from feasibility import SWEEPS, perturb_all, val_set
from robustness_grid import eval_set
from runlog import RunConfig
from wafer import ROOT

OUT = ROOT / "results" / "abstain"
NONE = wafer.CLASS_TO_ID["none"]
COVERAGES = list(range(50, 101, 5))


def thresholds_for(conf_val, coverages=COVERAGES):
    """Top-probability threshold that keeps c% of the validation maps automatic."""
    return {c: float(np.quantile(conf_val, 1 - c / 100)) if c < 100 else 0.0 for c in coverages}


def gate_stats(proba, y, threshold):
    """Coverage and error rates when maps with top probability < threshold go to a person."""
    pred, auto = proba.argmax(1), proba.max(1) >= threshold
    defect, clean_none = y != NONE, y == NONE
    auto_def = auto & defect
    return {
        "coverage": auto.mean(),
        "escape_auto": ((pred == NONE) & auto_def).sum() / max(auto_def.sum(), 1),
        "escape_all": ((pred == NONE) & defect).sum() / max(defect.sum(), 1),
        "escapes_auto_count": int(((pred == NONE) & auto_def).sum()),
        "overkill_auto": ((pred != NONE) & auto & clean_none).sum() / max((auto & clean_none).sum(), 1),
        "error_auto": ((pred != y) & auto).sum() / max(auto.sum(), 1),
        "error_all": (pred != y).mean(),
    }


def pick(args):
    gates = json.loads(GATES.read_text()) if GATES.exists() else {}
    maps, y = val_set(args.seed)
    for clf in get_classifiers(args.models.split(","), args.seed):
        conf = clf.proba(maps).max(1)
        t = thresholds_for(conf, [args.coverage])[args.coverage]
        gates[f"{clf.name}@{args.coverage}"] = t
        print(f"{clf.name}: threshold {t:.4f} keeps {args.coverage}% of {len(y)} validation maps automatic")
    GATES.parent.mkdir(parents=True, exist_ok=True)
    GATES.write_text(json.dumps(gates, indent=1))


def curves(args):
    OUT.mkdir(parents=True, exist_ok=True)
    rc = RunConfig(OUT / "run_config_curves.json", args)
    vmaps, _ = val_set(args.seed)
    maps, y, _ = eval_set(args.per_class, args.seed)
    centers = np.random.default_rng(args.seed).uniform(0, 360, size=len(maps))
    rows = []
    for clf in get_classifiers(args.models.split(","), args.seed):
        th = thresholds_for(clf.proba(vmaps).max(1))
        for knob, levels in SWEEPS.items():
            for level in levels:
                proba = clf.proba(perturb_all(maps, knob, level, centers))
                for c, t in th.items():
                    rows.append({"model": clf.name, "knob": knob, "level": level, "val_coverage": c,
                                 "threshold": t, **gate_stats(proba, y, t)})
            print(f"{clf.name}: {knob} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "curves.csv", index=False)

    show = [("p_drop", 0.2), ("coarsen", 2), ("occl_remove", 0.2), ("occl_pass", 0.2)]
    fig, axes = plt.subplots(1, len(show), figsize=(4.2 * len(show), 3.6), sharey=True)
    for ax, (knob, level) in zip(axes, show):
        for model, g in df[(df["knob"] == knob) & (df["level"] == level)].groupby("model", sort=False):
            ax.plot(g["coverage"], g["escape_auto"], marker=".", label=model)
        ax.set_title(f"{knob} {level}")
        ax.set_xlabel("coverage (share classified automatically)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("escape rate among automatic defect wafers")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "curves.png", dpi=130)
    rc.save(outputs=["curves.csv", "curves.png"])
    print(f"saved to {OUT}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pk = sub.add_parser("pick")
    pk.add_argument("--models", default="cnn,cnn_aug_all")
    pk.add_argument("--coverage", type=int, default=90)
    pk.add_argument("--seed", type=int, default=0)
    cv = sub.add_parser("curves")
    cv.add_argument("--models", default="cnn,cnn_aug_all")
    cv.add_argument("--per-class", type=int, default=150)
    cv.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    pick(args) if args.cmd == "pick" else curves(args)


if __name__ == "__main__":
    main()
