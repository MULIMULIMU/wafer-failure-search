"""Which model family goes on as "the repaired model": the rule that was fixed before the results.

  python choose_model.py [--search r3_remove,r3_fd,...] [--seeds 3]
From results/spec/spec_table.csv (spec_check.py): for each model family, the number of required
("shall") spec items its models pass, summed over the model seeds. An item counts as passed for a
model when all of its checks pass. The family with the most passed items is chosen; a tie goes to
the family with the lower share of defect targets on which TPE+shrink finds a failure (mean over
the model seeds, from the search summaries). Families with fewer than --seeds models are left out.
Output: results/analysis/model_choice.csv, best family first

  python choose_model.py --name resnet18 --search r3_resnet18
The same count for a table written by spec_check.py --name (another device under test). Its
families are not candidates of the rule above: model_choice_<name>.csv only puts their counts
next to the main table.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts run with python -I

import pandas as pd

from compare_search import family_table
from wafer import ROOT

SPEC_TABLE = ROOT / "results" / "spec" / "spec_table.csv"
OUT = ROOT / "results" / "analysis"


def items_passed(spec):
    """One row per family: passed required items summed over its models, and where items failed."""
    shall = spec[spec["level"] == "shall"]
    item = shall.groupby(["family", "model", "id"])["result"].agg(lambda r: bool((r == "PASS").all())).reset_index()
    rows = []
    for fam, g in item.groupby("family"):
        per_model = g.groupby("model")["result"].sum().sort_index()
        failed = g[~g["result"]].groupby("id").size()
        rows.append({"family": fam, "model_seeds": len(per_model), "items": int(g["id"].nunique()),
                     "items_passed": int(per_model.sum()), "items_passed_per_seed": " ".join(str(int(v)) for v in per_model),
                     "items_failed": " ".join(f"{i}:{n}" for i, n in failed.items())})
    return pd.DataFrame(rows)


def rank(table):
    """Most passed items first; ties by the lower found rate (families without a search come last in a tie)."""
    t = table.sort_values(["items_passed", "found_rate_defect"], ascending=[False, True], na_position="last")
    t = t.reset_index(drop=True)
    t.insert(0, "rank", range(1, len(t) + 1))
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", default="r3_remove,r3_augmix,r3_b3,r3_b3_ref,r3_fr,r3_combo,r3_tta,r3_fd",
                    help="search runs with the TPE+shrink found rate of the families, comma-separated")
    ap.add_argument("--seeds", type=int, default=3, help="model seeds a family needs to be a candidate")
    ap.add_argument("--name", default="", help="count the items of spec_table_<name>.csv; no family is chosen")
    args = ap.parse_args()
    suffix = f"_{args.name}" if args.name else ""
    t = items_passed(pd.read_csv(SPEC_TABLE.with_name(f"spec_table{suffix}.csv")))
    t = t[t["model_seeds"] >= args.seeds]
    s = family_table(args.search.split(","))
    s = s[s["method"] == "tpe_shrink"].drop_duplicates("family")  # a family in several runs: the first run
    t = t.merge(s[["family", "tag", "found_rate_defect_mean"]].rename(
        columns={"tag": "search", "found_rate_defect_mean": "found_rate_defect"}), on="family", how="left")
    t = rank(t)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / f"model_choice{suffix}.csv", index=False)
    print(t.round(3).to_string(index=False))
    if not args.name:
        print(f"chosen: {t['family'].iloc[0]}")


if __name__ == "__main__":
    main()
