"""Second repair round, step 1: collect the failures of a repaired model on TRAINING-lot wafers.

The search (TPE + shrink, the same 40-query budget as everywhere) runs on a class-balanced sample
of training wafers that the model labels correctly with P(true) >= --min-conf. Every valid failure
is kept with its perturbation settings, so train_feedback.py can re-create the maps. Only training
lots are used: the search targets and the regression fixtures come from test lots, so nothing
that is fed back into training overlaps with what the retrained model is tested on.

  python mine_failures.py --model cnn_aug_all --occlusion remove
  python mine_failures.py --model cnn_aug_all --occlusion pass
Output: results/feedback/mined_<model>_<occlusion>.csv (one row per failure) and
        mined_<model>_<occlusion>_run_config.json (how many wafers were sampled, kept and broken)
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts run with python -I

import numpy as np
import optuna
import pandas as pd

import wafer
from classifiers import get_classifier
from failure_search import SPACE, Problem, tpe_shrink_search
from runlog import RunConfig
from wafer import CLASSES, ROOT

OUT = ROOT / "results" / "feedback"
NONE = wafer.CLASS_TO_ID["none"]


def sample_training_wafers(split, y, per_class, n_none, seed):
    """Row numbers of a class-balanced sample of the training wafers the models were trained on."""
    rows = np.flatnonzero((split["split"] == "train") & split["used"])
    rng = np.random.default_rng(seed + 11)
    out = []
    for c in range(len(CLASSES)):
        pool = rows[y[rows] == c]
        out.extend(rng.choice(pool, size=min(n_none if c == NONE else per_class, len(pool)), replace=False))
    return np.array(sorted(out))


def confident(clf, maps, y, min_conf, batch=512):
    """Which maps the model labels correctly with P(true) >= min_conf."""
    ok = []
    for i in range(0, len(maps), batch):
        p = clf.proba(maps[i:i + batch])
        yy = y[i:i + batch]
        ok.append((p.argmax(1) == yy) & (p[np.arange(len(yy)), yy] >= min_conf))
    return np.concatenate(ok)


def mine(clf, wafers, budget, occl_mode, rng):
    """Run the search on each (wafer id, map, label); return one row per valid failure."""
    rows = []
    for wid, m, y in wafers:
        prob = Problem(m, y, clf, budget, occl_mode=occl_mode)
        tpe_shrink_search(prob, rng)
        seen = set()
        for r in prob.records:
            key = tuple(round(float(r[k]), 4) for k in SPACE)
            if r["failure"] and key not in seen:  # the shrink step can repeat a setting
                seen.add(key)
                rows.append({"wafer_id": wid, "true": y, "occl_mode": occl_mode, **{k: r[k] for k in SPACE},
                             "magnitude": r["magnitude"], "pred": r["pred"], "failure_type": r["failure_type"],
                             "query": r["query"]})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="the model whose failures are collected")
    ap.add_argument("--occlusion", choices=wafer.OCCLUSION_MODES, default="remove")
    ap.add_argument("--per-class", type=int, default=300, help="training wafers sampled per defect class")
    ap.add_argument("--n-none", type=int, default=600, help="defect-free training wafers sampled")
    ap.add_argument("--budget", type=int, default=40)
    ap.add_argument("--min-conf", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=0, help="data split seed")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    stem = f"mined_{args.model}_{args.occlusion}"
    rc = RunConfig(OUT / f"{stem}_run_config.json", args)
    t0 = time.time()

    maps, meta = wafer.load_processed()
    split = pd.read_csv(wafer.PROCESSED / f"split_seed{args.seed}.csv")
    y = meta["y"].to_numpy()
    idx = sample_training_wafers(split, y, args.per_class, args.n_none, args.seed)
    clf = get_classifier(args.model, args.seed)
    keep = idx[confident(clf, [maps[i] for i in idx], y[idx], args.min_conf)]
    print(f"{len(idx)} training wafers sampled, {len(keep)} labelled correctly with P >= {args.min_conf}", flush=True)

    rng = np.random.default_rng([args.seed, wafer.OCCLUSION_MODES.index(args.occlusion)])
    rows = mine(clf, [(int(i), maps[i], int(y[i])) for i in keep], args.budget, args.occlusion, rng)
    cols = ["wafer_id", "true", "occl_mode", *SPACE, "magnitude", "pred", "failure_type", "query"]
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(OUT / f"{stem}.csv", index=False)
    broken = df.groupby("true")["wafer_id"].nunique().reindex(range(len(CLASSES)), fill_value=0)
    counts = {"sampled": int(len(idx)), "kept": int(len(keep)), "wafers_with_failure": int(df["wafer_id"].nunique()),
              "failures": int(len(df)), "by_type": df["failure_type"].value_counts().to_dict(),
              "kept_by_class": {CLASSES[c]: int((y[keep] == c).sum()) for c in range(len(CLASSES))},
              "wafers_with_failure_by_class": {CLASSES[c]: int(n) for c, n in broken.items()}}
    print(counts, flush=True)
    rc.save(counts=counts, outputs=[f"{stem}.csv"])
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
