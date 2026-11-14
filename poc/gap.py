"""A1: generalization gap of augmentation retraining, from the robustness rows (robustness_v4.py).

For perturbation type t, with the gain of a model family on t measured as the change in macro-F1
against the baseline CNN family at the standard level of t (mean over model seeds):

  in-type gain   G_in(t)  = gain of the all-types model on t
  held-out gain  G_out(t) = gain of the model trained on all types except t (leave-one-out) on t
  gap            gap(t)   = G_in(t) - G_out(t)
  relative gap            = gap(t) / G_in(t)     (spec S7 target: at most 0.5)

The single-type models (cnn_aug_only_<type>) give the full transfer matrix: gain of the model
trained on type s alone, measured on type t.

  python gap.py --rows r1,r1_cross [--prefix cnn_aug] [--suffix _fr] [--baseline cnn] [--name <name>]
--prefix cnn_augmix for the AugMix models; --suffix for a variant of the same families (the part
of the family name after the knob set); --baseline for the family the gains are measured against
(resnet18 for the larger network); --name for the rows of another data split or variant, so that
the files of the first analysis are kept. A type without a leave-one-out family gets no gap.
Outputs: results/analysis/gap_<name>.csv and transfer_<name>.csv (<name>: the prefix by default)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts run with python -I

import pandas as pd

from wafer import ROOT

ROWS = ROOT / "results" / "robustness_v4"
OUT = ROOT / "results" / "analysis"
TYPES = {  # type -> (family suffix, standard levels at which the type is measured)
    "noise": ("noise", [("p_add", 0.1)]),
    "drop": ("drop", [("p_drop", 0.3)]),
    "coarsen": ("coarsen", [("coarsen", 2.0)]),
    "occl": ("occl", [("occl_remove", 0.2), ("occl_pass", 0.2)]),
}


def family_means(tags):
    rows = pd.concat([pd.read_csv(ROWS / f"{t}_rows.csv") for t in tags])
    rows = rows.drop_duplicates(["model", "knob", "level"])
    return rows.groupby(["family", "knob", "level"])["macro_f1"].agg(["mean", "std", "count"]).reset_index()


def gain(fam, f, levels, baseline="cnn"):
    """Mean gain over the given (knob, level) conditions, against the baseline family."""
    vals = []
    for knob, level in levels:
        a = fam[(fam["family"] == f) & (fam["knob"] == knob) & (fam["level"] == level)]
        b = fam[(fam["family"] == baseline) & (fam["knob"] == knob) & (fam["level"] == level)]
        if a.empty or b.empty:
            return float("nan")
        vals.append(a["mean"].iloc[0] - b["mean"].iloc[0])
    return sum(vals) / len(vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="r1,r1_cross")
    ap.add_argument("--prefix", default="cnn_aug")
    ap.add_argument("--suffix", default="", help="family name ending after the knob set, e.g. _fr")
    ap.add_argument("--name", default="", help="name of the output files (default: the prefix)")
    ap.add_argument("--baseline", default="cnn", help="family the gains are measured against")
    args = ap.parse_args()
    name = args.name or args.prefix
    OUT.mkdir(parents=True, exist_ok=True)
    fam = family_means(args.rows.split(","))
    gap_rows = []
    for t, (suffix, levels) in TYPES.items():
        g_in = gain(fam, f"{args.prefix}_all{args.suffix}", levels, args.baseline)
        g_out = gain(fam, f"{args.prefix}_no_{suffix}{args.suffix}", levels, args.baseline)
        gap_rows.append({"type": t, "in_type_gain": g_in, "held_out_gain": g_out, "gap": g_in - g_out,
                         "relative_gap": (g_in - g_out) / g_in if g_in else float("nan"),
                         "S7_pass": (g_in - g_out) <= 0.5 * g_in if g_in > 0 else False})
    gap = pd.DataFrame(gap_rows)
    gap.to_csv(OUT / f"gap_{name}.csv", index=False)
    print(gap.round(3).to_string(index=False))
    trans = []
    for s, (s_suffix, _) in TYPES.items():
        row = {"trained_on": s}
        for t, (_, levels) in TYPES.items():
            row[t] = gain(fam, f"{args.prefix}_only_{s_suffix}{args.suffix}", levels, args.baseline)
        trans.append(row)
    trans = pd.DataFrame(trans)
    if trans.drop(columns="trained_on").notna().any().any():
        trans.to_csv(OUT / f"transfer_{name}.csv", index=False)
        print(trans.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
