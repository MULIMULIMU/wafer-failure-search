"""Search results of several runs side by side, per model family and method.

  python compare_search.py --tags r3_remove,r3_set2 [--families cnn,cnn_aug_all] [--name set2]
A tag may carry the data split in front, 1:r3_split1 (default: split 0).
From the summary files of failure_search.py (results/search/summary_seed<split>_<tag>.csv): share of
defect targets with a valid failure, share of defect-free targets with an overkill failure, wafers
with an escape and median magnitude of the smallest failure. Search repeats are averaged per model
first, then the mean and standard deviation over the model seeds of a family are reported.
Output: results/analysis/search_<name>.csv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts run with python -I

import pandas as pd

from wafer import ROOT

SEARCH = ROOT / "results" / "search"
OUT = ROOT / "results" / "analysis"
METRICS = ["found_rate_defect", "found_rate_none", "wafers_with_escape", "wafers_with_misclass", "wafers_with_overkill",
           "median_min_mag", "clean_errors"]


def family_table(tags, families=None):
    rows = []
    for tag in tags:
        split, _, run = tag.rpartition(":")
        s = pd.read_csv(SEARCH / f"summary_seed{split or 0}_{run}.csv")
        s["family"] = s["model"].str.replace(r"_m\d+(?=$|_)", "", regex=True)
        if families:
            s = s[s["family"].isin(families)]
        per_model = s.groupby(["family", "method", "model"])[METRICS].mean().reset_index()
        t = per_model.groupby(["family", "method"])[METRICS].agg(["mean", "std"])
        t.columns = [f"{a}_{b}" for a, b in t.columns]
        t = t.reset_index()
        t.insert(0, "tag", tag)
        t["model_seeds"] = per_model.groupby(["family", "method"]).size().to_numpy()
        rows.append(t)
    return pd.concat(rows, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", required=True, help="search runs, comma-separated")
    ap.add_argument("--families", default="", help="only these model families (default: all in the runs)")
    ap.add_argument("--name", default="runs")
    args = ap.parse_args()
    t = family_table(args.tags.split(","), args.families.split(",") if args.families else None)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / f"search_{args.name}.csv", index=False)
    cols = ["tag", "family", "method", "model_seeds", "found_rate_defect_mean", "found_rate_defect_std",
            "found_rate_none_mean", "wafers_with_escape_mean", "median_min_mag_mean"]
    print(t[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
