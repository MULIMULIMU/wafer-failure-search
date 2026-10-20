"""Blind human check of the failures the searchers found: does the perturbed map still deserve
its original label? The sheet hides which method found each failure and what the classifier
predicted, so the answer depends only on the picture.

  python label_sheet.py make <tag> [<tag> ...] [--model cnn] [--per-method 12] [--name v3]
      -> results/labeling/<name>/sheet_*.png, sheet.csv (fill in), key.csv (do not open while labelling)
  python label_sheet.py score <name>
      -> share of failures whose label still holds, per method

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


def make(args):
    rec = pd.concat([pd.read_csv(SEARCH / f"records_seed0_{t}.csv") for t in args.tags])
    rec = rec[rec["failure"] & (rec["model"] == args.model) & (rec["seed"] == 0)]
    if "occl_mode" not in rec:
        rec["occl_mode"] = "remove"
    best = rec.loc[rec.groupby(["method", "wafer_id"])["magnitude"].idxmin()]
    rng = np.random.default_rng(0)
    picks = []
    for _, g in best.groupby("method"):
        picks.append(g.sample(n=min(args.per_method, len(g)), random_state=int(rng.integers(1 << 31))))
    items = pd.concat(picks).sample(frac=1, random_state=1).reset_index(drop=True)
    items.insert(0, "item", np.arange(1, len(items) + 1))

    out = LABELS / args.name
    out.mkdir(parents=True, exist_ok=True)
    maps, _ = wafer.load_processed()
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
    key = items[["item", "method", "wafer_id", "true", "pred", "magnitude"] + KNOBS].copy()
    key["pred_label"] = key["pred"].map(lambda i: CLASSES[int(i)])
    key.to_csv(out / "key.csv", index=False)
    print(f"{len(items)} items in {out} ({items['method'].value_counts().to_dict()})")


def score(args):
    out = LABELS / args.name
    sheet = pd.read_csv(out / "sheet.csv", encoding="utf-8-sig", dtype={"kept": str})
    key = pd.read_csv(out / "key.csv")
    d = key.merge(sheet[["item", "kept"]], on="item")
    d["kept"] = d["kept"].fillna("").str.strip().str.lower()
    d = d[d["kept"].isin(["y", "n", "?"])]
    if d.empty:
        print("no answers yet: fill the `kept` column of sheet.csv with y / n / ?")
        return
    table = d.groupby("method")["kept"].value_counts().unstack(fill_value=0)
    table["labelled"] = table.sum(axis=1)
    table["label_still_holds"] = (table.get("y", 0) / table["labelled"]).round(2)
    print(table.to_string())
    table.to_csv(out / "scores.csv")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    mk = sub.add_parser("make")
    mk.add_argument("tags", nargs="+")
    mk.add_argument("--model", default="cnn")
    mk.add_argument("--per-method", type=int, default=12)
    mk.add_argument("--name", default="v3")
    sc = sub.add_parser("score")
    sc.add_argument("name")
    args = ap.parse_args()
    make(args) if args.cmd == "make" else score(args)


if __name__ == "__main__":
    main()
