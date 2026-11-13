"""Budget sweep: does a repaired model stay harder to break when the search gets more queries?

A weak search can make a model look robust, so the R3 search (same 80 targets, 3 repeats) is
repeated with larger budgets for the baseline and the repaired model family:
  TPE+shrink   one run per budget (failure_search.py --budget B --tag sweep_<model>_b<B>)
  random       one run at the largest budget (tag sweep_<model>_rand<B>); random search does not
               depend on the budget, so smaller budgets are read from the same run (failure found
               within the first B queries)
The 40-query numbers of the original R3 run are added for reference. Wafers a model already gets
wrong unperturbed are left out, as in failure_search.summarize.

  python budget_sweep.py [--families cnn,cnn_aug_all] [--budgets 80,160,320] [--reference r3_remove]
Outputs: results/analysis/budget_sweep.csv (one row per model, method and budget),
         budget_sweep_family.csv (mean and std over model seeds), budget_sweep.png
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

import wafer
from regression import with_seed
from wafer import ROOT

SEARCH = ROOT / "results" / "search"
OUT = ROOT / "results" / "analysis"
NONE = wafer.CLASS_TO_ID["none"]
KEYS = ["model", "method", "seed", "wafer_id"]


def _read(kind, tag, **kw):
    for ext in (".csv", ".csv.gz"):
        path = SEARCH / f"{kind}_seed0_{tag}{ext}"
        if path.exists():
            return pd.read_csv(path, **kw)
    raise FileNotFoundError(f"{kind}_seed0_{tag}.csv")


def first_failures(tag):
    """Per (model, method, repeat, wafer): the query index of the first valid failure of any type
    and of the first escape (NaN if none), plus the label and whether the clean map was correct."""
    rec = _read("records", tag, usecols=KEYS + ["true", "query", "failure", "failure_type"])
    calls = _read("calls", tag, usecols=KEYS + ["clean_correct"])
    base = rec.groupby(KEYS)["true"].first().reset_index()
    f = rec[rec["failure"]]
    base = base.merge(f.groupby(KEYS)["query"].min().rename("first_any").reset_index(), on=KEYS, how="left")
    esc = f[f["failure_type"] == "escape"].groupby(KEYS)["query"].min().rename("first_escape").reset_index()
    return base.merge(esc, on=KEYS, how="left").merge(calls, on=KEYS, how="left")


def rates(t, budget):
    """Found rates within `budget` queries, averaged over the search repeats."""
    t = t[t["clean_correct"].fillna(True).astype(bool)]
    rows = []
    for _, g in t.groupby("seed"):
        defect, none = g[g["true"] != NONE], g[g["true"] == NONE]
        rows.append({"found_rate_defect": (defect["first_any"] < budget).mean(),
                     "found_rate_none": (none["first_any"] < budget).mean() if len(none) else np.nan,
                     "wafers_with_escape": float((defect["first_escape"] < budget).sum()),
                     "targets_defect": len(defect), "targets_none": len(none)})
    return pd.DataFrame(rows).mean().to_dict()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default="cnn,cnn_aug_all", help="baseline family first")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--budgets", default="80,160,320")
    ap.add_argument("--reference", default="r3_remove", help="tag of the original 40-query run")
    args = ap.parse_args()
    budgets = [int(b) for b in args.budgets.split(",")]
    families = args.families.split(",")
    ref = first_failures(args.reference)
    rows = []
    for fam in families:
        for k in [int(s) for s in args.seeds.split(",")]:
            m = with_seed(fam, k)
            for method in ("random", "tpe_shrink"):
                t = ref[(ref["model"] == m) & (ref["method"] == method)]
                rows.append({"family": fam, "model": m, "method": method, "budget": 40, "source": args.reference, **rates(t, 40)})
            rnd = first_failures(f"sweep_{m}_rand{max(budgets)}")
            for b in [40] + budgets:
                rows.append({"family": fam, "model": m, "method": "random", "budget": b,
                             "source": f"sweep_{m}_rand{max(budgets)}", **rates(rnd, b)})
            for b in budgets:
                rows.append({"family": fam, "model": m, "method": "tpe_shrink", "budget": b, "source": f"sweep_{m}_b{b}",
                             **rates(first_failures(f"sweep_{m}_b{b}"), b)})
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "budget_sweep.csv", index=False)

    # one curve per method: random search is read from its single long run, so the original run only
    # supplies the 40-query point of TPE+shrink
    main_rows = df[(df["source"] != args.reference) | (df["method"] == "tpe_shrink")]
    metrics = ["found_rate_defect", "found_rate_none", "wafers_with_escape"]
    fam = main_rows.groupby(["family", "method", "budget"], sort=False)[metrics].agg(["mean", "std"])
    fam.columns = [f"{a}_{b}" for a, b in fam.columns]
    fam = fam.reset_index()
    fam.to_csv(OUT / "budget_sweep_family.csv", index=False)
    print(fam.round(3).to_string(index=False))
    wide = fam.pivot_table(index=["method", "budget"], columns="family", values="found_rate_defect_mean")
    wide["points_below_baseline"] = 100 * (wide[families[0]] - wide[families[-1]])
    print(wide.round(3).to_string())
    print("original 40-query run, for reference:")
    print(df[df["source"] == args.reference].groupby(["family", "method"])[metrics].mean().round(3).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    colors = {families[0]: "#c0392b", families[-1]: "#1f77b4"}
    names = {"cnn": "baseline CNN", "cnn_aug_all": "all-types augmentation"}
    for ax, method in zip(axes, ("random", "tpe_shrink")):
        for f in families:
            g = fam[(fam["family"] == f) & (fam["method"] == method)].sort_values("budget")
            ax.errorbar(g["budget"], g["found_rate_defect_mean"], yerr=g["found_rate_defect_std"].fillna(0), marker="o",
                        capsize=3, color=colors.get(f), label=names.get(f, f))
        ax.set_xscale("log", base=2)
        ax.set_xticks([40] + budgets, [str(b) for b in [40] + budgets])
        ax.set_title({"random": "random search", "tpe_shrink": "TPE + shrink"}[method])
        ax.set_xlabel("classifier queries per wafer")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("defect targets with a valid failure found\n(mean over 3 model seeds)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "budget_sweep.png", dpi=130)
    print(f"saved to {OUT}")


if __name__ == "__main__":
    main()
