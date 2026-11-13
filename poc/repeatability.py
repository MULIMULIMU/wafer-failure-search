"""Repeatability of failures under the perturbation's random draw.

The search fixed the noise seed (0), so a failure with a noise knob (added or missed failures) is
one random draw of that noise. Here failures are replayed with noise seeds 1..N: the perturbation
settings stay the same, only the random pattern changes. A replayed map counts only if it still
passes the validity rules. Failures without a noise knob are deterministic and must replay
identically, which doubles as a self-check.

  python repeatability.py fixtures --models cnn,cnn_m1,cnn_m2,cnn_aug_all,... [--reference cnn]
      the regression fixtures on every model (results/analysis/):
        repeatability_rows.csv      one row per fixture, noise seed and model
        repeatability_fixtures.csv  per fixture: share of the new seeds on which the map is still valid
                                    and the reference model (the one the fixtures came from) still fails
        repeatability_models.csv    per model: fixtures passed under each noise seed (valid replays only)
  python repeatability.py search --tag r3_remove --models cnn,cnn_m1,cnn_m2,cnn_aug_all,...
      every valid failure of a search run, replayed on the model it was found on. A failure is
      "repeatable" if it has no noise knob, or if it is still a valid failure on at least --min-share
      of the new seeds. -> repeatable_failures_<tag>.csv (one row per failure) and
      repeatable_found_<tag>.csv (per model, method and search repeat: share of targets with any
      failure and with a repeatable failure)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts run with python -I

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import regression
import wafer
from runlog import RunConfig
from wafer import ROOT

OUT = ROOT / "results" / "analysis"
SEARCH = ROOT / "results" / "search"
NONE = wafer.CLASS_TO_ID["none"]
KEYS = ["model", "method", "seed", "wafer_id"]


def _replay_one(m, params, seed, label):
    p = wafer.apply(m, params, seed=seed)
    return p, wafer.validity(m, p, label=label)["valid"]


def replay(fx, maps, seed, n_jobs=1):
    """The perturbed maps of a table of failures (one map per row) under another noise seed, and
    whether each is still valid."""
    jobs = [(m, {**{k: r[k] for k in regression.KNOBS}, "occl_mode": r["occl_mode"]}, seed, int(r["true"]))
            for m, (_, r) in zip(maps, fx.iterrows())]
    if n_jobs == 1:
        out = [_replay_one(*j) for j in jobs]
    else:
        out = Parallel(n_jobs=n_jobs, batch_size=64)(delayed(_replay_one)(*j) for j in jobs)
    return [p for p, _ in out], np.array([v for _, v in out], dtype=bool)


def failure_type(y, pred):
    return np.where(pred == y, "", np.where(y == NONE, "overkill", np.where(pred == NONE, "escape", "misclass")))


# ---------------------------------------------------------------- regression fixtures

def run_replays(fx, maps, classifiers, seeds):
    y = fx["true"].to_numpy()
    rows = []
    for s in seeds:
        perts, valid = replay(fx, maps, s)
        for clf in classifiers:
            pred = clf.proba(perts).argmax(1)
            rows.append(pd.DataFrame({"fixture_id": fx["fixture_id"].to_numpy(), "noise_seed": s, "model": clf.name,
                                      "valid": valid, "pred": pred, "passed": pred == y,
                                      "failure_type": failure_type(y, pred)}))
    return pd.concat(rows, ignore_index=True)


def per_fixture(rows, fx, reference):
    """Reproduction rate of each fixture on the reference model over the new seeds (seed 0 excluded)."""
    r = rows[(rows["model"] == reference) & (rows["noise_seed"] > 0)].merge(
        fx[["fixture_id", "baseline_failure_type"]], on="fixture_id")
    r["reproduced"] = r["valid"] & ~r["passed"]
    r["same_type"] = r["reproduced"] & (r["failure_type"] == r["baseline_failure_type"])
    out = r.groupby("fixture_id")[["valid", "reproduced", "same_type"]].mean().reset_index()
    out = fx[["fixture_id", "wafer_id", "true_label", "baseline_failure_type", "magnitude", "p_add", "p_drop"]].merge(out)
    out["noise_knob"] = (out["p_add"] > 0) | (out["p_drop"] > 0)
    return out


def per_model(rows):
    """Fixtures passed per noise seed, counting only replays that are still valid."""
    v = rows[rows["valid"]]
    t = v.groupby(["model", "noise_seed"]).agg(valid=("passed", "size"), passed=("passed", "sum")).reset_index()
    t["pass_share"] = t["passed"] / t["valid"]
    return t


def fixtures(args):
    from classifiers import get_classifiers
    rc = RunConfig(OUT / "run_config_repeatability.json", args)
    fx, maps, _, _ = regression.load_suite()
    names = list(dict.fromkeys([args.reference] + args.models.split(",")))
    rows = run_replays(fx, maps, get_classifiers(names), range(args.seeds + 1))
    rows.to_csv(OUT / "repeatability_rows.csv", index=False)
    per_fx = per_fixture(rows, fx, args.reference)
    per_fx.to_csv(OUT / "repeatability_fixtures.csv", index=False)
    models = per_model(rows)
    models.to_csv(OUT / "repeatability_models.csv", index=False)

    det = per_fx[~per_fx["noise_knob"]]
    print(f"fixtures without a noise knob: {len(det)}, all reproduce on every seed: {bool((det['reproduced'] == 1).all())}")
    noisy = per_fx[per_fx["noise_knob"]]
    summary = noisy.groupby("baseline_failure_type")["reproduced"].agg(
        fixtures="size", mean="mean", at_least_90pct=lambda r: (r >= 0.9).mean(), below_50pct=lambda r: (r < 0.5).mean())
    print(f"fixtures with a noise knob: {len(noisy)}; reproduction on {args.reference} over {args.seeds} new seeds")
    print(summary.round(3).to_string())
    new = models[models["noise_seed"] > 0].groupby("model")["passed"].agg(["mean", "min", "max"])
    new["seed0"] = models[models["noise_seed"] == 0].set_index("model")["passed"]
    print(new.round(1).to_string())
    rc.save(models=names, outputs=["repeatability_rows.csv", "repeatability_fixtures.csv", "repeatability_models.csv"])


# ---------------------------------------------------------------- failures of a search run

def repeatable_failures(rec, maps, classifiers, seeds, min_share=0.5, n_jobs=1):
    """Every valid failure in the search records, with the share of new noise seeds on which it is
    still a valid failure of the model it was found on. Failures without a noise knob are 1.0."""
    f = rec[rec["failure"]].copy()
    f["noise_knob"] = (f["p_add"] > 0) | (f["p_drop"] > 0)
    f["reproduced"] = 1.0
    for clf in classifiers:
        sel = f.index[(f["model"] == clf.name) & f["noise_knob"]]
        if not len(sel):
            continue
        part = f.loc[sel]
        part_maps = [maps[int(i)] for i in part["wafer_id"]]
        y = part["true"].to_numpy()
        hits = np.zeros(len(part))
        for s in seeds:
            perts, valid = replay(part, part_maps, s, n_jobs)
            hits += valid & (clf.proba(perts).argmax(1) != y)
        f.loc[sel, "reproduced"] = hits / len(seeds)
    f["repeatable"] = f["reproduced"] >= min_share
    return f


def found_rates(rec, failures, calls):
    """Per model, method and search repeat: share of the targets (those the model gets right
    unperturbed) with any valid failure and with a repeatable one; the same for escapes."""
    t = rec.groupby(KEYS)["true"].first().reset_index().merge(calls[KEYS + ["clean_correct"]], on=KEYS, how="left")
    t = t[t["clean_correct"].fillna(True).astype(bool)]
    flags = {"any": failures, "repeatable": failures[failures["repeatable"]]}
    for name, f in flags.items():
        t[f"found_{name}"] = t.merge(f[KEYS].drop_duplicates().assign(hit=True), on=KEYS, how="left")["hit"].fillna(False).to_numpy(bool)
        e = f[f["failure_type"] == "escape"]
        t[f"escape_{name}"] = t.merge(e[KEYS].drop_duplicates().assign(hit=True), on=KEYS, how="left")["hit"].fillna(False).to_numpy(bool)
    rows = []
    for key, g in t.groupby(["model", "method", "seed"]):
        defect, none = g[g["true"] != NONE], g[g["true"] == NONE]
        row = dict(zip(["model", "method", "seed"], key), targets_defect=len(defect), targets_none=len(none))
        for name in flags:
            row[f"found_rate_defect_{name}"] = defect[f"found_{name}"].mean()
            row[f"found_rate_none_{name}"] = none[f"found_{name}"].mean() if len(none) else np.nan
            row[f"wafers_with_escape_{name}"] = int(defect[f"escape_{name}"].sum())
        rows.append(row)
    return pd.DataFrame(rows)


def search(args):
    from classifiers import get_classifiers
    rc = RunConfig(OUT / f"run_config_repeatable_{args.tag}.json", args)
    models, methods = args.models.split(","), args.methods.split(",")
    rec = pd.read_csv(SEARCH / f"records_seed0_{args.tag}.csv")
    rec = rec[rec["model"].isin(models) & rec["method"].isin(methods)].reset_index(drop=True)
    calls = pd.read_csv(SEARCH / f"calls_seed0_{args.tag}.csv")
    maps, _ = wafer.load_processed()
    f = repeatable_failures(rec, maps, get_classifiers(models), range(1, args.seeds + 1), args.min_share, n_jobs=4)
    cols = KEYS + ["true", "query", "magnitude", "failure_type", "noise_knob", "reproduced", "repeatable"]
    f[cols].to_csv(OUT / f"repeatable_failures_{args.tag}.csv", index=False)
    rates = found_rates(rec, f, calls)
    rates["family"] = rates["model"].str.replace(r"_m\d+(?=$|_)", "", regex=True)
    rates.to_csv(OUT / f"repeatable_found_{args.tag}.csv", index=False)

    noisy = f[f["noise_knob"]]
    print(f"{len(f)} valid failures, {len(noisy)} with a noise knob; of those, repeatable "
          f"(>= {args.min_share:.0%} of {args.seeds} new seeds): {noisy['repeatable'].mean():.1%}; "
          f"mean reproduction {noisy['reproduced'].mean():.1%}")
    num = [c for c in rates.columns if c.startswith(("found_rate", "wafers_with"))]
    per_model_mean = rates.groupby(["family", "method", "model"])[num].mean()
    print(per_model_mean.groupby(["family", "method"]).mean().round(3).to_string())
    rc.save(outputs=[f"repeatable_failures_{args.tag}.csv", f"repeatable_found_{args.tag}.csv"])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    fx = sub.add_parser("fixtures")
    fx.add_argument("--models", required=True)
    fx.add_argument("--seeds", type=int, default=20, help="number of new noise seeds (1..N); seed 0 is the original")
    fx.add_argument("--reference", default="cnn", help="the model the fixtures were found on")
    se = sub.add_parser("search")
    se.add_argument("--tag", required=True, help="search run (results/search/records_seed0_<tag>.csv)")
    se.add_argument("--models", required=True)
    se.add_argument("--methods", default="random,tpe_shrink")
    se.add_argument("--seeds", type=int, default=20)
    se.add_argument("--min-share", type=float, default=0.5)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"fixtures": fixtures, "search": search}[args.cmd](args)


if __name__ == "__main__":
    main()
