"""Replay the failures a search run found on one model against other models.

For every target wafer on which the source model had a valid failure in the given search run, the
smallest such failure is re-created and classified by each model in --models. The share that now
passes says how specific these failures are to the model they were found on (0% on the source
itself, by construction): a retrained model is compared with other model seeds of the old recipe,
since a different seed alone already "fixes" part of them.

  python replay_failures.py --tag r3_remove --source cnn_aug_all --models cnn_aug_all_m1,cnn_aug_all_fd
Output: results/analysis/replay_<tag>_<source>.csv (one row per failure and model)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts run with python -I

import pandas as pd

import wafer
from regression import KNOBS
from wafer import CLASSES, ROOT

SEARCH = ROOT / "results" / "search"
OUT = ROOT / "results" / "analysis"


def smallest_failures(rec, source):
    """The smallest valid failure per target wafer that the source model showed in the run."""
    f = rec[rec["failure"] & (rec["model"] == source)].sort_values("magnitude")
    return f.drop_duplicates("wafer_id").sort_values("wafer_id").reset_index(drop=True)


def replay(failures, maps, classifiers):
    perts = [wafer.apply(maps[int(r["wafer_id"])], {**{k: r[k] for k in KNOBS}, "occl_mode": r["occl_mode"]}, seed=0)
             for _, r in failures.iterrows()]
    rows = []
    for clf in classifiers:
        pred = clf.proba(perts).argmax(1)
        rows.append(pd.DataFrame({"wafer_id": failures["wafer_id"], "true": failures["true"],
                                  "source_failure_type": failures["failure_type"], "magnitude": failures["magnitude"],
                                  "model": clf.name, "pred": pred, "passed": pred == failures["true"].to_numpy()}))
    return pd.concat(rows, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="search run (results/search/records_seed0_<tag>.csv)")
    ap.add_argument("--source", required=True, help="model whose failures are replayed")
    ap.add_argument("--models", required=True, help="models that classify the replayed failures")
    args = ap.parse_args()
    from classifiers import get_classifiers
    rec = pd.read_csv(SEARCH / f"records_seed0_{args.tag}.csv")
    failures = smallest_failures(rec, args.source)
    maps, _ = wafer.load_processed()
    names = list(dict.fromkeys([args.source] + args.models.split(",")))
    out = replay(failures, maps, get_classifiers(names))
    out["true_label"] = out["true"].map(lambda i: CLASSES[int(i)])
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / f"replay_{args.tag}_{args.source}.csv", index=False)
    t = out.groupby("model", sort=False)["passed"].agg(failures="size", passed="sum", share="mean")
    by_type = out.pivot_table(index="model", columns="source_failure_type", values="passed", aggfunc="mean", sort=False)
    print(f"{len(failures)} failures of {args.source} in {args.tag}: {failures['failure_type'].value_counts().to_dict()}")
    print(t.join(by_type.add_prefix("share_")).round(3).to_string())


if __name__ == "__main__":
    main()
