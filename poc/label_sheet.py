"""Blind human check of the failures the searchers found: does the perturbed map still deserve
its original label? The sheet hides which method found each failure and what the classifier
predicted, so the answer depends only on the picture.

  python label_sheet.py make <tag> [<tag> ...] --name v3 --per-method 12
      up to per-method failures from each search method (the smallest failure per wafer)
  python label_sheet.py make r2_remove r2_pass --name r25 --total 20 --min-overkill 8 --models cnn,svm
      `total` failures balanced over failure types, at least `min-overkill` of them overkill
  python label_sheet.py make r5 --name r6 --per-method 15 --methods random,tpe_shrink,agent_v3p,agent_hybrid \
      --overkill-from r2b_remove r2b_pass --repeat-from v3 --n-repeat 10
      15 failures per listed method, plus the smallest overkill failure of every defect-free target
      in the --overkill-from runs
  ... --repeat-from v3 --n-repeat 10
      also mix in items from an earlier batch, to measure repeatability (same person, same picture)

  Outputs in results/labeling/<name>/: sheet_*.png and reference.png (look at these), sheet.csv
  (fill in), key.csv (do not open while labelling).

  python label_sheet.py score <name>
      share of failures whose label still holds, by method and by failure type; repeatability
      against the earlier batch when repeats were mixed in (attribute agreement analysis)

In sheet.csv write y (label still holds), n (label changed) or ? (unsure) in the column `kept`.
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
from eda import show
from wafer import CLASSES, ROOT

SEARCH = ROOT / "results" / "search"
LABELS = ROOT / "results" / "labeling"
KNOBS = ["coarsen", "p_add", "p_drop", "occl_center", "occl_width", "occl_mode"]
PER_SHEET = 12


def _failures(tags, models, seeds):
    # ignore_index: every file starts its row numbers at 0, and the idxmin lookup below needs unique ones
    rec = pd.concat([pd.read_csv(SEARCH / f"records_seed0_{t}.csv") for t in tags], ignore_index=True)
    rec = rec[rec["failure"] & rec["model"].isin(models) & rec["seed"].isin(seeds)].copy()
    if "occl_mode" not in rec:
        rec["occl_mode"] = "remove"
    if "failure_type" not in rec:
        none = wafer.CLASS_TO_ID["none"]
        rec["failure_type"] = np.where(rec["pred"] == none, "escape", "misclass")
    # the smallest failure per (model, method, wafer, occlusion mode)
    return rec.loc[rec.groupby(["model", "method", "wafer_id", "occl_mode"])["magnitude"].idxmin()]


def _pick_balanced(best, total, min_overkill, rng):
    parts, left = [], total
    ok = best[best["failure_type"] == "overkill"]
    if min_overkill and len(ok):
        take = ok.sample(n=min(min_overkill, len(ok), total), random_state=int(rng.integers(1 << 31)))
        parts.append(take)
        left -= len(take)
    rest = best.drop(pd.concat(parts).index) if parts else best
    # spread the remainder over (failure type, true class) cells as evenly as possible
    cells = [g.sample(frac=1, random_state=int(rng.integers(1 << 31))) for _, g in rest.groupby(["failure_type", "true"])]
    order = []
    for i in range(max((len(c) for c in cells), default=0)):
        order.extend(c.iloc[[i]] for c in cells if i < len(c))
    if order and left > 0:
        parts.append(pd.concat(order[:left]))
    return pd.concat(parts) if parts else best.iloc[:0]


def _reference(out, maps, meta):
    """Two typical examples per class, to keep the class definitions in view while labelling."""
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, len(CLASSES), figsize=(1.7 * len(CLASSES), 3.8))
    for j, c in enumerate(CLASSES):
        pool = np.flatnonzero((meta["label"] == c) & (meta["die_size"] > 100) & (meta["h"] >= 25))
        for i, k in enumerate(rng.choice(pool, size=2, replace=False)):
            show(axes[i, j], maps[k], c if i == 0 else "")
    fig.suptitle("reference examples (red = failing die)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "reference.png", dpi=110)
    plt.close(fig)


def make(args):
    rng = np.random.default_rng(args.seed)
    models, seeds = args.models.split(","), [int(s) for s in args.seeds.split(",")]
    best = _failures(args.tags, models, seeds)
    if args.methods:
        best = best[best["method"].isin(args.methods.split(","))]
    if args.total:
        items = _pick_balanced(best, args.total, args.min_overkill, rng)
    else:
        items = pd.concat(g.sample(n=min(args.per_method, len(g)), random_state=int(rng.integers(1 << 31)))
                          for _, g in best.groupby("method"))
    if args.overkill_from:  # every defect-free target with an overkill failure in these runs, smallest one each
        ok = _failures(args.overkill_from, models, seeds)
        ok = ok[ok["failure_type"] == "overkill"]
        items = pd.concat([items, ok.loc[ok.groupby("wafer_id")["magnitude"].idxmin()]], ignore_index=True)
    items = items.assign(repeat_of="")
    if args.repeat_from:
        old = pd.read_csv(LABELS / args.repeat_from / "key.csv")
        old = old.sample(n=min(args.n_repeat, len(old)), random_state=int(rng.integers(1 << 31)))
        old = old.assign(repeat_of=old["item"].map(lambda i: f"{args.repeat_from}#{i}"))
        if "failure_type" not in old:
            old["failure_type"] = np.where(old["pred"] == wafer.CLASS_TO_ID["none"], "escape", "misclass")
        if "occl_mode" not in old:
            old["occl_mode"] = "remove"
        items = pd.concat([items, old.drop(columns=["item"])])
    items = items.sample(frac=1, random_state=int(rng.integers(1 << 31))).reset_index(drop=True)
    items.insert(0, "item", np.arange(1, len(items) + 1))

    out = LABELS / args.name
    out.mkdir(parents=True, exist_ok=True)
    maps, meta = wafer.load_processed()
    _reference(out, maps, meta)
    for s in range(0, len(items), PER_SHEET):
        chunk = items.iloc[s:s + PER_SHEET]
        fig, axes = plt.subplots(3, 8, figsize=(16, 7))
        for ax in axes.ravel():
            ax.axis("off")
        for k, (_, r) in enumerate(chunk.iterrows()):
            i, j = divmod(k, 4)
            m = maps[int(r["wafer_id"])]
            pert = wafer.apply(m, {key: r[key] for key in KNOBS}, seed=0)
            for col, img, title in [(2 * j, m, f"#{r['item']} original\n{CLASSES[int(r['true'])]}"),
                                    (2 * j + 1, pert, f"#{r['item']} perturbed\nstill {CLASSES[int(r['true'])]}?")]:
                axes[i, col].axis("on")
                show(axes[i, col], img, title)
        fig.tight_layout()
        fig.savefig(out / f"sheet_{s // PER_SHEET + 1}.png", dpi=110)
        plt.close(fig)

    sheet = items[["item"]].copy()
    sheet["true_label"] = items["true"].map(lambda i: CLASSES[int(i)])
    sheet["kept"] = ""
    sheet["note"] = ""
    sheet.to_csv(out / "sheet.csv", index=False, encoding="utf-8-sig")
    cols = ["item", "model", "method", "failure_type", "wafer_id", "true", "pred", "magnitude", "repeat_of"] + KNOBS
    key = items[[c for c in cols if c in items]].copy()
    key["pred_label"] = key["pred"].map(lambda i: CLASSES[int(i)])
    key.to_csv(out / "key.csv", index=False)
    print(f"{len(items)} items in {out}: {items['failure_type'].value_counts().to_dict()}, "
          f"methods {items['method'].value_counts().to_dict()}, repeats {int((items['repeat_of'] != '').sum())}")


def _answers(name):
    out = LABELS / name
    sheet = pd.read_csv(out / "sheet.csv", encoding="utf-8-sig", dtype={"kept": str})
    key = pd.read_csv(out / "key.csv", dtype={"repeat_of": str})
    d = key.merge(sheet[["item", "kept"]], on="item")
    d["kept"] = d["kept"].fillna("").str.strip().str.lower()
    return d


def score(args):
    out = LABELS / args.name
    d = _answers(args.name)
    d["repeat_of"] = d.get("repeat_of", pd.Series("", index=d.index)).fillna("")
    new, rep = d[d["repeat_of"] == ""], d[d["repeat_of"] != ""]
    new = new[new["kept"].isin(["y", "n", "?"])]
    if new.empty:
        print("no answers yet: fill the `kept` column of sheet.csv with y / n / ?")
        return
    for by in ["method", "failure_type"]:
        if by not in new:
            continue
        table = new.groupby(by)["kept"].value_counts().unstack(fill_value=0)
        table["labelled"] = table.sum(axis=1)
        table["label_still_holds"] = (table.get("y", 0) / table["labelled"]).round(2)
        print(table.to_string())
        table.to_csv(out / f"scores_by_{by}.csv")
    if len(rep):  # repeatability: same person, same picture, two sessions
        pairs = []
        for _, r in rep.iterrows():
            batch, item = r["repeat_of"].split("#")
            prev = _answers(batch)
            before = prev.loc[prev["item"] == int(item), "kept"]
            pairs.append({"item": r["item"], "now": r["kept"], "before": before.iloc[0] if len(before) else ""})
        p = pd.DataFrame(pairs)
        p = p[p["now"].isin(["y", "n", "?"]) & p["before"].isin(["y", "n", "?"])]
        agree = (p["now"] == p["before"]).mean() if len(p) else float("nan")
        print(f"repeatability: {int((p['now'] == p['before']).sum())}/{len(p)} repeated items answered the same ({agree:.0%})")
        p.to_csv(out / "repeatability.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    mk = sub.add_parser("make")
    mk.add_argument("tags", nargs="+")
    mk.add_argument("--models", default="cnn")
    mk.add_argument("--seeds", default="0", help="search repeats to draw from")
    mk.add_argument("--per-method", type=int, default=8)
    mk.add_argument("--total", type=int, default=0, help="if set: this many items balanced over failure types")
    mk.add_argument("--min-overkill", type=int, default=0)
    mk.add_argument("--methods", default="", help="only these search methods (default: all in the runs)")
    mk.add_argument("--overkill-from", nargs="*", default=[],
                    help="runs from which the smallest overkill failure of every defect-free target is added")
    mk.add_argument("--repeat-from", default="")
    mk.add_argument("--n-repeat", type=int, default=10)
    mk.add_argument("--name", default="v3")
    mk.add_argument("--seed", type=int, default=0)
    sc = sub.add_parser("score")
    sc.add_argument("name")
    args = ap.parse_args()
    make(args) if args.cmd == "make" else score(args)


if __name__ == "__main__":
    main()
