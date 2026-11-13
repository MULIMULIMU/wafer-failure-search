"""Regression suite: validated failures frozen as fixtures, re-run against any model.

  python regression.py build --tags r2_remove,r2_pass --model cnn --n 150
      take the smallest valid failure per (wafer, occlusion mode) that the baseline model showed
      in the given search runs, sample up to n of them balanced over failure types, and store
      them in regression/: fixtures.csv (wafer id, label, perturbation, baseline outcome),
      fixture_maps.npz (the original wafer maps, so the suite runs without the full dataset)
      and clean_set.npz/.csv (unperturbed test wafers, 25 per class, as a sanity check)
  python regression.py run --model cnn_aug_all
      re-create every perturbed map, classify it, and report per-fixture outcomes plus totals
      -> results/regression/<model>.csv and <model>.json
  python regression.py accept --model cnn_aug_all
      record this model's per-fixture outcomes as the accepted reference (regression/accepted.csv);
      later models are checked for regressions: fixtures the accepted model passes but they fail
  python regression.py matrix --pairs cnn:cnn_aug_all,cnn_aug_all:cnn_aug_all_ew1
      for each pair of model families (before:after) and each model seed, from the per-fixture
      outcomes of `run`: fixtures the change fixed (failed before, pass after) and fixtures it broke
      (passed before, fail after), in total and by failure type; each family is also compared with
      itself across model seeds (rows with before == after), which is the amount of change that
      retraining alone produces -> results/analysis/regression_matrix.csv

WM-811K is listed on Kaggle under CC0 (public domain); the fixture maps are a small subset of it.
The original source is MIR Lab (Wu, Jang and Chen, IEEE TSM 2015).
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts run with python -I

import numpy as np
import pandas as pd

import wafer
from wafer import CLASSES, ROOT

SUITE = ROOT / "regression"
OUT = ROOT / "results" / "regression"
NONE = wafer.CLASS_TO_ID["none"]
KNOBS = ["coarsen", "p_add", "p_drop", "occl_center", "occl_width"]


def _pack(maps):
    shapes = np.array([m.shape for m in maps], dtype=np.int32)
    offsets = np.concatenate([[0], np.cumsum(shapes[:, 0] * shapes[:, 1])]).astype(np.int64)
    return {"maps_flat": np.concatenate([m.ravel() for m in maps]).astype(np.uint8), "shapes": shapes, "offsets": offsets}


def _unpack(z):
    return [z["maps_flat"][z["offsets"][i]:z["offsets"][i + 1]].reshape(z["shapes"][i]) for i in range(len(z["shapes"]))]


def select_fixtures(rec, n, seed=0):
    """Smallest valid failure per (wafer, occlusion mode), then a sample balanced over failure types."""
    f = rec[rec["failure"]].sort_values("magnitude")
    best = f.drop_duplicates(["wafer_id", "occl_mode"]).copy()
    rng = np.random.default_rng(seed)
    types = sorted(best["failure_type"].unique())
    per_type = max(1, n // max(len(types), 1))
    parts = []
    for t in types:
        g = best[best["failure_type"] == t]
        parts.append(g.sample(n=min(per_type, len(g)), random_state=int(rng.integers(1 << 31))))
    chosen = pd.concat(parts)
    rest = best.drop(chosen.index)
    if len(chosen) < n and len(rest):
        chosen = pd.concat([chosen, rest.sample(n=min(n - len(chosen), len(rest)), random_state=seed)])
    chosen = chosen.sort_values(["failure_type", "true", "wafer_id"]).reset_index(drop=True)
    out = pd.DataFrame({
        "fixture_id": np.arange(len(chosen)),
        "wafer_id": chosen["wafer_id"].astype(int),
        "true": chosen["true"].astype(int),
        "true_label": chosen["true"].map(lambda i: CLASSES[int(i)]),
        "baseline_pred": chosen["pred"].astype(int),
        "baseline_failure_type": chosen["failure_type"],
        "magnitude": chosen["magnitude"],
        "occl_mode": chosen["occl_mode"],
        **{k: chosen[k] for k in KNOBS},
    })
    out["noise_seed"] = 0
    return out


def build(args):
    from robustness_grid import eval_set
    SUITE.mkdir(exist_ok=True)
    rec = pd.concat([pd.read_csv(ROOT / "results" / "search" / f"records_seed0_{t}.csv") for t in args.tags.split(",")])
    rec = rec[rec["model"] == args.model]
    fx = select_fixtures(rec, args.n)
    maps, _ = wafer.load_processed()
    fx.to_csv(SUITE / "fixtures.csv", index=False)
    np.savez_compressed(SUITE / "fixture_maps.npz", **_pack([maps[i] for i in fx["wafer_id"]]))
    cmaps, cy, cidx = eval_set(per_class=25, seed=0)
    np.savez_compressed(SUITE / "clean_set.npz", **_pack(cmaps))
    pd.DataFrame({"wafer_id": cidx, "true": cy, "true_label": [CLASSES[i] for i in cy]}).to_csv(SUITE / "clean_set.csv", index=False)
    print(f"{len(fx)} fixtures: {fx['baseline_failure_type'].value_counts().to_dict()}; clean set {len(cy)} wafers")


def load_suite():
    fx = pd.read_csv(SUITE / "fixtures.csv")
    maps = _unpack(np.load(SUITE / "fixture_maps.npz"))
    clean = pd.read_csv(SUITE / "clean_set.csv")
    cmaps = _unpack(np.load(SUITE / "clean_set.npz"))
    return fx, maps, clean, cmaps


def evaluate(clf, fx, maps, clean, cmaps):
    """Per-fixture outcome and totals. A fixture passes when the model is right or abstains
    (an abstained map goes to a person, so it is not an escape)."""
    perts = [wafer.apply(m, {**{k: r[k] for k in KNOBS}, "occl_mode": r["occl_mode"]}, seed=int(r["noise_seed"]))
             for m, (_, r) in zip(maps, fx.iterrows())]
    decide = getattr(clf, "decide", None)
    proba, abstain = decide(perts) if decide else (clf.proba(perts), np.zeros(len(perts), bool))
    pred = proba.argmax(1)
    y = fx["true"].to_numpy()
    wrong = (pred != y) & ~abstain
    ftype = np.where(~wrong, "", np.where(y == NONE, "overkill", np.where(pred == NONE, "escape", "misclass")))
    out = fx[["fixture_id", "wafer_id", "true_label", "baseline_failure_type"]].copy()
    out["pred"], out["abstained"], out["passed"], out["failure_type"] = pred, abstain, ~wrong, ftype
    cpred = clf.proba(cmaps).argmax(1)
    cy = clean["true"].to_numpy()
    defect, nonew = y != NONE, y == NONE
    totals = {
        "fixtures": int(len(fx)),
        "passed": int((~wrong).sum()),
        "abstained": int(abstain.sum()),
        "escapes": int((ftype == "escape").sum()),
        "misclass": int((ftype == "misclass").sum()),
        "overkill": int((ftype == "overkill").sum()),
        "escape_rate": float((ftype == "escape").sum() / max(defect.sum(), 1)),
        "overkill_rate": float((ftype == "overkill").sum() / max(nonew.sum(), 1)),
        "clean_accuracy": float((cpred == cy).mean()),
        "clean_wafers": int(len(cy)),
    }
    return out, totals


def regressions(outcomes, accepted):
    """Fixtures the accepted model passed that this model fails."""
    m = outcomes.merge(accepted[["fixture_id", "passed"]], on="fixture_id", suffixes=("", "_accepted"))
    return m[m["passed_accepted"] & ~m["passed"]]


def run(args):
    from classifiers import get_classifier
    OUT.mkdir(parents=True, exist_ok=True)
    out, totals = evaluate(get_classifier(args.model), *load_suite())
    acc_path = SUITE / "accepted.csv"
    if acc_path.exists():
        acc = pd.read_csv(acc_path)
        totals["accepted_model"] = acc["model"].iloc[0]
        totals["regressions"] = int(len(regressions(out, acc)))
    out.to_csv(OUT / f"{args.model}.csv", index=False)
    (OUT / f"{args.model}.json").write_text(json.dumps(totals, indent=1))
    print(json.dumps(totals, indent=1))
    return totals


def accept(args):
    from classifiers import get_classifier
    out, totals = evaluate(get_classifier(args.model), *load_suite())
    out.insert(0, "model", args.model)
    out.to_csv(SUITE / "accepted.csv", index=False)
    print(f"accepted {args.model}: {totals['passed']}/{totals['fixtures']} fixtures pass")


def with_seed(family, k):
    """Model name for model seed k: the _m<k> suffix goes before any _tta<n> / _cc<n> / _gate<c> wrapper."""
    m = re.fullmatch(r"(.+?)((?:_tta\d+|_cc\d+|_gate\d+)*)", family)
    return m.group(1) + (f"_m{k}" if k else "") + m.group(2)


def fixed_and_broken(before, after):
    """Counts for one pair of per-fixture outcome tables (columns fixture_id, passed,
    baseline_failure_type): fixed = failed before and pass after; broken = the reverse."""
    m = before[["fixture_id", "baseline_failure_type", "passed"]].merge(
        after[["fixture_id", "passed"]], on="fixture_id", suffixes=("_before", "_after"))
    fixed, broken = ~m["passed_before"] & m["passed_after"], m["passed_before"] & ~m["passed_after"]
    row = {"fixtures": len(m), "pass_before": int(m["passed_before"].sum()), "pass_after": int(m["passed_after"].sum()),
           "fixed": int(fixed.sum()), "broken": int(broken.sum())}
    for t in ("escape", "misclass", "overkill"):
        of_type = m["baseline_failure_type"] == t
        row[f"fixed_{t}"], row[f"broken_{t}"] = int((fixed & of_type).sum()), int((broken & of_type).sum())
    return row


def matrix(args):
    seeds = [int(s) for s in args.seeds.split(",")]
    pairs = [tuple(p.split(":")) for p in args.pairs.split(",")]
    todo = [(a, b, str(k), with_seed(a, k), with_seed(b, k)) for a, b in pairs for k in seeds]
    # reference: two model seeds of the same recipe also differ on some fixtures, so every family is
    # compared with itself across seeds; a change only stands out when it exceeds these counts
    for fam in dict.fromkeys(f for pair in pairs for f in pair):
        todo += [(fam, fam, f"{i}>{j}", with_seed(fam, i), with_seed(fam, j))
                 for i, j in zip(seeds, seeds[1:] + seeds[:1]) if i != j]
    rows = []
    for a, b, label, ma, mb in todo:
        pa, pb = OUT / f"{ma}.csv", OUT / f"{mb}.csv"
        if not (pa.exists() and pb.exists()):
            print(f"skipped {ma} -> {mb}: run `regression.py run` for both first")
            continue
        rows.append({"before": a, "after": b, "seed": label, **fixed_and_broken(pd.read_csv(pa), pd.read_csv(pb))})
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "regression_matrix.csv", index=False)
    cols = ["pass_before", "pass_after", "fixed", "broken", "broken_escape", "broken_misclass", "broken_overkill"]
    print(df.groupby(["before", "after"], sort=False)[cols].agg(["mean", "min", "max"]).round(1).to_string())


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--tags", default="r2_remove,r2_pass")
    b.add_argument("--model", default="cnn")
    b.add_argument("--n", type=int, default=150)
    for name in ("run", "accept"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True)
    mx = sub.add_parser("matrix")
    mx.add_argument("--pairs", required=True, help="before:after model families, comma-separated")
    mx.add_argument("--seeds", default="0,1,2", help="model seeds; each pair is compared seed by seed")
    args = ap.parse_args()
    {"build": build, "run": run, "accept": accept, "matrix": matrix}[args.cmd](args)


if __name__ == "__main__":
    main()
