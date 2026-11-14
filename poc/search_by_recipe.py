"""Search results by training recipe, by defect class and by wafer, from the outputs of failure_search.py.

  python search_by_recipe.py recipes --tags r3_remove,r3_recipes [--split 0] [--name recipes]
      One row per model family (training recipe) and search method: share of defect targets with a
      valid failure (mean and std over model seeds), share of defect-free targets with an overkill
      failure, wafers with an escape, and what the smallest failure per wafer is made of: the share
      by dominant knob (the knob contributing most to the magnitude), for defect targets
      (smallest_by_*) and for the overkill failures on defect-free targets (overkill_by_*). For a
      family trained on all perturbation types but one, `held_out_share` is the share of the type
      it was not trained on among the defect targets; for a family trained on a single type,
      `trained_share` is the share of that type.
      -> results/analysis/search_recipes_<name>.csv
  python search_by_recipe.py classes --tag r3_pool [--also-in r3_other] [--split 0] [--name pool]
      One row per model family, method and class: number of target wafers, share with a valid
      failure and share with an escape (mean and std over model seeds); and per family and method
      the share over all defect targets, pooled and class-balanced (mean of the per-class shares,
      the quantity the 8-per-class target sets estimate), and the share with a failure no larger
      than magnitude 0.5, 1 and 2. --tag takes one run, or several runs of different models
      (comma-separated). With --also-in only the target wafers that are also targets of that run
      are kept: models searched on different target sets are then compared on the wafers the two
      sets share.
      -> results/analysis/search_classes_<name>.csv and search_classes_<name>_total.csv
  python search_by_recipe.py wafers --tag r3_remove,r3_resnet18 --pairs cnn:resnet18 [--name resnet18]
      One row per method, model family and target wafer: the share of the search runs (model
      seeds x repeats) that found a valid failure. Then, per pair of families, whether they break
      on the same wafers: the rank correlation of these shares over the defect targets.
      -> results/analysis/search_wafers_<name>.csv and search_wafers_<name>_pairs.csv

Targets a model already gets wrong unperturbed are left out, as in the search summaries.
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts run with python -I

import numpy as np
import pandas as pd

from vulnerability import dominant_knob
from wafer import CLASSES, ROOT

SEARCH = ROOT / "results" / "search"
OUT = ROOT / "results" / "analysis"
KEYS = ["model", "method", "seed", "wafer_id"]
KNOBS = ("noise", "read as passing", "resolution", "sector")  # the names dominant_knob gives
TYPE_KNOB = {"noise": "noise", "drop": "read as passing", "coarsen": "resolution", "occl": "sector"}
NONE = CLASSES.index("none")


def family(name):
    return re.sub(r"_m\d+(?=$|_)", "", name)


def recipe_knob(fam):
    """("held_out" | "trained", knob) for a leave-one-out or single-type family, else ("", "")."""
    m = re.fullmatch(r"[a-z0-9]+_aug_(no|only)_(noise|drop|coarsen|occl)", fam)
    return (("held_out" if m.group(1) == "no" else "trained"), TYPE_KNOB[m.group(2)]) if m else ("", "")


def smallest_failures(rec):
    """The smallest valid failure of each run on each wafer, with its dominant knob."""
    f = rec[rec["failure"]].reset_index(drop=True)
    best = f.loc[f.groupby(KEYS)["magnitude"].idxmin()].copy()
    best["knob"] = dominant_knob(best).to_numpy()
    return best[KEYS + ["magnitude", "failure_type", "knob"]]


def _seed_mean(g, column):
    """Mean and std over models of a per-run share: runs are averaged within a model first."""
    per_model = g.groupby(["model", "seed"])[column].mean().groupby("model").mean()
    return per_model.mean(), per_model.std()


def recipe_table(per_wafer, rec):
    pw = per_wafer[per_wafer["clean_correct"]].copy()
    pw["family"] = pw["model"].map(family)
    pw = pw.merge(smallest_failures(rec), on=KEYS, how="left")
    rows = []
    for (fam, method), g in pw.groupby(["family", "method"]):
        defect, none = g[~g["is_none"]], g[g["is_none"]]
        hit = defect[defect["found"]]
        mean, std = _seed_mean(defect, "found")
        row = {"family": fam, "method": method, "model_seeds": defect["model"].nunique(),
               "targets_defect": defect["wafer_id"].nunique(), "found_rate_defect": mean, "found_rate_defect_std": std,
               "found_rate_none": _seed_mean(none, "found")[0] if len(none) else np.nan,
               "wafers_with_escape": defect.groupby(["model", "seed"])["has_escape"].sum().mean(),
               "median_smallest_magnitude": hit["magnitude"].median()}
        for k in KNOBS:
            row[f"smallest_by_{k.replace(' ', '_')}"] = (hit["knob"] == k).mean() if len(hit) else np.nan
        hit_none = none[none["found"]]  # the same for the overkill failures on defect-free targets
        for k in KNOBS:
            row[f"overkill_by_{k.replace(' ', '_')}"] = (hit_none["knob"] == k).mean() if len(hit_none) else np.nan
        role, knob = recipe_knob(fam)
        row["held_out_share"] = (hit["knob"] == knob).mean() if role == "held_out" and len(hit) else np.nan
        row["trained_share"] = (hit["knob"] == knob).mean() if role == "trained" and len(hit) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def class_tables(per_wafer):
    pw = per_wafer[per_wafer["clean_correct"]].copy()
    pw["family"] = pw["model"].map(family)
    by_class, totals = [], []
    for (fam, method), g in pw.groupby(["family", "method"]):
        per_class = {}
        for y, c in g.groupby("true"):
            found, found_std = _seed_mean(c, "found")
            escape, _ = _seed_mean(c, "has_escape")
            by_class.append({"family": fam, "method": method, "class": CLASSES[int(y)], "wafers": c["wafer_id"].nunique(),
                             "found_rate": found, "found_rate_std": found_std, "escape_rate": escape})
            # per model, for the class-balanced share
            per_class[int(y)] = c.groupby(["model", "seed"])["found"].mean().groupby("model").mean()
        defect, none = g[~g["is_none"]], g[g["is_none"]]
        pooled, pooled_std = _seed_mean(defect, "found")
        balanced = pd.DataFrame({y: s for y, s in per_class.items() if y != NONE}).mean(axis=1)  # per model
        row = {"family": fam, "method": method, "model_seeds": defect["model"].nunique(),
               "defect_wafers": defect["wafer_id"].nunique(), "defect_free_wafers": none["wafer_id"].nunique(),
               "found_rate_defect_pooled": pooled, "found_rate_defect_pooled_std": pooled_std,
               "found_rate_defect_class_balanced": balanced.mean(), "found_rate_defect_class_balanced_std": balanced.std(),
               "escape_rate_defect_pooled": _seed_mean(defect, "has_escape")[0],
               "found_rate_none": _seed_mean(none, "found")[0] if len(none) else np.nan}
        for col in sorted(c for c in defect.columns if re.fullmatch(r"le[\d.]+_q\d+", c)):
            budget = int(col.split("_q")[1])
            if budget == max(int(c.split("_q")[1]) for c in defect.columns if re.fullmatch(r"le[\d.]+_q\d+", c)):
                # share of defect targets with a failure no larger than this magnitude, at the full budget
                row[f"found_rate_defect_magnitude_{col.split('_q')[0]}"] = _seed_mean(defect, col)[0]
        totals.append(row)
    return pd.DataFrame(by_class), pd.DataFrame(totals)


def wafer_shares(per_wafer):
    """Per method, model family and target wafer: the share of the runs that found a valid failure."""
    pw = per_wafer[per_wafer["clean_correct"]].copy()
    pw["family"] = pw["model"].map(family)
    g = pw.groupby(["method", "family", "wafer_id", "true", "is_none"])["found"]
    return g.agg(found_share="mean", runs="size").reset_index()


def family_agreement(shares, pairs):
    """Do two model families break on the same wafers? Spearman rank correlation of the per-wafer
    shares over the defect targets both were searched on, per method."""
    rows = []
    defect = shares[~shares["is_none"]]
    for method, m in defect.groupby("method"):
        wide = m.pivot(index="wafer_id", columns="family", values="found_share")
        for a, b in pairs:
            both = wide[[a, b]].dropna()
            rows.append({"method": method, "family_a": a, "family_b": b, "defect_wafers": len(both),
                         "rank_correlation": both[a].rank().corr(both[b].rank()),
                         "found_share_a": both[a].mean(), "found_share_b": both[b].mean(),
                         "mean_abs_difference": (both[a] - both[b]).abs().mean()})
    return pd.DataFrame(rows)


def shared_targets(per_wafer, other):
    """The rows of the target wafers that are also targets of another run."""
    return per_wafer[per_wafer["wafer_id"].isin(set(other["wafer_id"]))]


def _read(kind, tag, split):
    return pd.read_csv(SEARCH / f"{kind}_seed{split}_{tag}.csv")


def read_runs(kind, tags, split):
    """The files of several runs as one table. Each model may be in one of the runs only: its rows
    from two runs (two target sets) would be averaged together."""
    frames, run_of = [], {}
    for tag in tags:
        f = _read(kind, tag, split)
        for model in f["model"].unique():
            if model in run_of:
                raise SystemExit(f"{model} is in both {run_of[model]} and {tag}: give runs of different models")
            run_of[model] = tag
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("recipes")
    r.add_argument("--tags", required=True, help="search runs, comma-separated")
    r.add_argument("--split", type=int, default=0, help="data split of the runs")
    r.add_argument("--name", default="recipes")
    c = sub.add_parser("classes")
    c.add_argument("--tag", required=True, help="search run, or several runs of different models, comma-separated")
    c.add_argument("--also-in", default="", help="keep only the target wafers that are also targets of this run")
    c.add_argument("--split", type=int, default=0)
    c.add_argument("--name", default="pool")
    w = sub.add_parser("wafers")
    w.add_argument("--tag", required=True, help="search run, or several runs of different models, comma-separated")
    w.add_argument("--pairs", required=True, help="pairs of model families to compare, a:b comma-separated")
    w.add_argument("--split", type=int, default=0)
    w.add_argument("--name", default="wafers")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    if args.command == "recipes":
        tags = args.tags.split(",")
        per_wafer = pd.concat([_read("per_wafer", t, args.split) for t in tags], ignore_index=True)
        rec = pd.concat([_read("records", t, args.split) for t in tags], ignore_index=True)
        t = recipe_table(per_wafer, rec)
        t.to_csv(OUT / f"search_recipes_{args.name}.csv", index=False)
        show = t[t["method"] == "tpe_shrink"].sort_values("found_rate_defect").drop(columns=["method", "targets_defect"])
        print(show.round(3).to_string(index=False))
    elif args.command == "wafers":
        shares = wafer_shares(read_runs("per_wafer", args.tag.split(","), args.split))
        pairs = family_agreement(shares, [tuple(p.split(":")) for p in args.pairs.split(",")])
        shares.to_csv(OUT / f"search_wafers_{args.name}.csv", index=False)
        pairs.to_csv(OUT / f"search_wafers_{args.name}_pairs.csv", index=False)
        print(pairs.round(3).to_string(index=False))
    else:
        per_wafer = read_runs("per_wafer", args.tag.split(","), args.split)
        if args.also_in:
            per_wafer = shared_targets(per_wafer, _read("per_wafer", args.also_in, args.split))
        by_class, totals = class_tables(per_wafer)
        by_class.to_csv(OUT / f"search_classes_{args.name}.csv", index=False)
        totals.to_csv(OUT / f"search_classes_{args.name}_total.csv", index=False)
        print(totals.round(3).to_string(index=False))
        wide = by_class[by_class["method"] == "tpe_shrink"].pivot(index="class", columns="family", values="found_rate")
        wide.insert(0, "wafers", by_class.drop_duplicates("class").set_index("class")["wafers"])
        print(wide.reindex(CLASSES).round(3).to_string())


if __name__ == "__main__":
    main()
