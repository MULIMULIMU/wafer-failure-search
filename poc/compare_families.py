"""Side-by-side robustness of pairs of model families at the standard perturbation levels.

  python compare_families.py --rows r1,r1_fr --pairs cnn_aug_all:cnn_aug_all_fr [--name fr]
For each pair (reference:candidate) and each condition (clean plus the levels of the leave-one-out
matrix), from the robustness rows (robustness_v4.py): macro-F1, escape rate and overkill rate of both
families (mean over model seeds, std for macro-F1) and the differences candidate - reference.
Output: results/analysis/compare_<name>.csv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts run with python -I

import pandas as pd

from wafer import ROOT

ROWS = ROOT / "results" / "robustness_v4"
OUT = ROOT / "results" / "analysis"
CONDITIONS = [("p_add", 0.0, "clean"), ("p_add", 0.1, "added noise 10%"), ("p_drop", 0.3, "read as passing 30%"),
              ("coarsen", 2.0, "lower resolution 2x"), ("occl_remove", 0.2, "sector cut out 20%"),
              ("occl_pass", 0.2, "sector read as passing 20%")]
METRICS = ["macro_f1", "escape_rate", "overkill_rate"]


def compare(rows, pairs):
    out = []
    for ref, cand in pairs:
        for knob, level, label in CONDITIONS:
            at = rows[(rows["knob"] == knob) & (rows["level"] == level)]
            a, b = at[at["family"] == ref], at[at["family"] == cand]
            if a.empty or b.empty:
                continue
            row = {"reference": ref, "candidate": cand, "condition": label, "seeds_reference": len(a), "seeds_candidate": len(b)}
            for m in METRICS:
                row[f"{m}_reference"], row[f"{m}_candidate"] = a[m].mean(), b[m].mean()
                row[f"{m}_diff"] = b[m].mean() - a[m].mean()
            row["macro_f1_std_reference"], row["macro_f1_std_candidate"] = a["macro_f1"].std(), b["macro_f1"].std()
            out.append(row)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True, help="robustness tags, comma-separated")
    ap.add_argument("--pairs", required=True, help="reference:candidate model families, comma-separated")
    ap.add_argument("--name", default="pairs")
    args = ap.parse_args()
    rows = pd.concat([pd.read_csv(ROWS / f"{t}_rows.csv") for t in args.rows.split(",")], ignore_index=True)
    rows = rows.drop_duplicates(["model", "knob", "level"])
    t = compare(rows, [tuple(p.split(":")) for p in args.pairs.split(",")])
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / f"compare_{args.name}.csv", index=False)
    cols = ["reference", "candidate", "condition", "macro_f1_reference", "macro_f1_candidate", "macro_f1_diff",
            "macro_f1_std_reference", "escape_rate_diff", "overkill_rate_diff"]
    print(t[cols].round(3).to_string(index=False))
    worst = t.assign(abs_diff=t["macro_f1_diff"].abs()).groupby(["reference", "candidate"])["abs_diff"].max()
    print("largest |difference in macro-F1| per pair:")
    print(worst.round(3).to_string())


if __name__ == "__main__":
    main()
