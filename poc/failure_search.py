"""Search for perturbations that make a classifier mislabel a wafer.

Every method gets the same budget of classifier queries per wafer:
  grid        coarse grid over all knobs, smallest perturbation first
  random      uniform samples from the search space
  tpe         Bayesian-style optimisation (Optuna TPE) on a penalty objective
  tpe_shrink  TPE, then the greedy shrink tool on its best failure (control for agent_v3)
  agent_v2    an LLM proposes batches of perturbations after seeing earlier results
  agent_v3    the same, plus a shrink tool it can call on a failure (agent.py)

A query counts as a failure when the perturbed map is still valid (wafer.validity: keeps at
least half of the original pattern dies and adds at most 10 points of failing dies) and the
predicted class is wrong. Outputs: results/search/records_*.csv (one row per query),
per_wafer_*.csv and summary_*.csv.

v2 (after the first run): rotation is out of the search space. It cost nothing, so a grid
that tried 45 degrees got "magnitude 0" failures that continuous samplers could never
reach, and part of the 45-degree effect is grid discretisation. Rotation sensitivity is
reported by robustness_grid.py instead. Random search and TPE can switch each knob off.

v3 (after the PoC write-up): stricter validity (failing-die growth limit), targets limited to
wafers both models label correctly with P(true) >= 0.9, a choice of occlusion mode
(--occlusion remove|pass), and the greedy shrink tool.
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts run with python -I

import numpy as np
import optuna
import pandas as pd

import wafer
from classifiers import get_classifiers
from robustness_grid import eval_set
from wafer import BOUNDS, CLASSES, ROOT

OUT = ROOT / "results" / "search"
SPACE = {  # name: (low, high); coarsen is an integer knob
    "coarsen": (1, BOUNDS["coarsen"]),
    "p_add": (0.0, BOUNDS["p_add"]),
    "p_drop": (0.0, BOUNDS["p_drop"]),
    "occl_center": (0.0, 360.0),
    "occl_width": (0.0, BOUNDS["occl_width"]),
}
SWITCHED = ["p_add", "p_drop", "occl_width"]  # knobs that can be switched off (value 0)


def clip_params(p):
    out = {}
    for k, (lo, hi) in SPACE.items():
        v = p.get(k, lo if k != "occl_center" else 0.0)
        try:
            v = float(v)
        except (TypeError, ValueError):
            v = lo
        v = min(max(v, lo), hi)
        out[k] = int(round(v)) if k == "coarsen" else v
    return out


class Problem:
    """One wafer, one classifier, a fixed query budget. evaluate() spends budget."""

    def __init__(self, m, y, clf, budget, noise_seed=0, occl_mode="remove"):
        self.m, self.y, self.clf, self.budget = m, y, clf, budget
        self.noise_seed, self.occl_mode = noise_seed, occl_mode
        self.records = []

    @property
    def remaining(self):
        return self.budget - len(self.records)

    def evaluate(self, params_list, source="search"):
        params_list = [clip_params(p) for p in params_list][: self.remaining]
        if not params_list:
            return []
        perts = [wafer.apply(self.m, {**p, "occl_mode": self.occl_mode}, seed=self.noise_seed) for p in params_list]
        proba = self.clf.proba(perts)
        new = []
        for p, pert, pr in zip(params_list, perts, proba):
            other = np.delete(pr, self.y)
            rec = dict(p)
            rec.update(wafer.validity(self.m, pert))
            rec.update({
                "query": len(self.records),
                "source": source,
                "occl_mode": self.occl_mode,
                "magnitude": wafer.magnitude(p),
                "pred": int(pr.argmax()),
                "p_true": float(pr[self.y]),
                "margin": float(pr[self.y] - other.max()),
            })
            rec["failure"] = bool(rec["valid"] and rec["pred"] != self.y)
            self.records.append(rec)
            new.append(rec)
        return new


def penalty_objective(rec):
    """Small is good: first push the margin below zero, then shrink the perturbation."""
    if not rec["valid"]:
        return 3.0
    return rec["magnitude"] / 4 + 2.0 * max(rec["margin"] + 0.02, 0.0)


# ---------------------------------------------------------------- shrink tool

def shrink_candidates(p):
    """One-step reductions of a setting: each active knob switched off or halved
    (coarsen stepped down), largest reduction first."""
    p = clip_params(p)
    out = []
    if p["coarsen"] > 1:
        out.append({**p, "coarsen": 1})
        if p["coarsen"] > 2:
            out.append({**p, "coarsen": p["coarsen"] - 1})
    for k in SWITCHED:
        if p[k] > 0:
            out += [{**p, k: 0.0}, {**p, k: p[k] / 2}]
    return sorted(out, key=wafer.magnitude)


def greedy_shrink(prob, base, max_queries):
    """Starting from a failing setting, keep any one-step reduction that still fails, until no
    reduction fails or max_queries are spent. Returns (smallest failing setting, queries used)."""
    current = clip_params(base)
    used = 0
    tried = set()
    while used < max_queries and prob.remaining > 0:
        cands = []
        for c in shrink_candidates(current):
            key = tuple(round(c[k], 4) for k in SPACE)
            if key not in tried:
                tried.add(key)
                cands.append(c)
        cands = cands[: min(max_queries - used, prob.remaining)]
        if not cands:
            break
        recs = prob.evaluate(cands, source="shrink")
        used += len(recs)
        fails = [r for r in recs if r["failure"]]
        if not fails:
            break
        best = min(fails, key=lambda r: r["magnitude"])
        if best["magnitude"] >= wafer.magnitude(current):
            break
        current = {k: best[k] for k in SPACE}
    return current, used


# ---------------------------------------------------------------- baseline searchers

def random_search(prob, rng):
    while prob.remaining > 0:
        p = {k: rng.uniform(lo, hi) for k, (lo, hi) in SPACE.items()}
        p["coarsen"] = int(rng.integers(1, BOUNDS["coarsen"] + 1))
        for k in SWITCHED:
            if rng.random() < 0.5:
                p[k] = 0.0
        prob.evaluate([p])


GRID = sorted(
    (dict(zip(["coarsen", "p_add", "p_drop", "occl_width"], v), occl_center=45.0)
     for v in itertools.product(range(1, BOUNDS["coarsen"] + 1), [0, 0.025, 0.05], [0, 0.15, 0.3], [0, 0.1, 0.2])),
    key=wafer.magnitude,
)


def grid_search(prob, rng=None):
    prob.evaluate(GRID[: prob.budget])


def _tpe_study(rng):
    sampler = optuna.samplers.TPESampler(seed=int(rng.integers(1 << 31)), n_startup_trials=10)
    return optuna.create_study(sampler=sampler)


def _tpe_step(study, prob):
    trial = study.ask()
    p = {"coarsen": trial.suggest_int("coarsen", *SPACE["coarsen"]),
         "occl_center": trial.suggest_float("occl_center", *SPACE["occl_center"])}
    for k in SWITCHED:
        on = trial.suggest_categorical(f"use_{k}", [False, True])
        p[k] = trial.suggest_float(k, *SPACE[k]) if on else 0.0
    rec = prob.evaluate([p])[0]
    study.tell(trial, penalty_objective(rec))


def tpe_search(prob, rng):
    study = _tpe_study(rng)
    while prob.remaining > 0:
        _tpe_step(study, prob)


def tpe_shrink_search(prob, rng, reserve=10):
    """TPE; once `reserve` queries are left and a failure exists, shrink the best failure, then
    hand any budget the shrink tool did not use back to TPE. (First v3 run: the leftover budget
    was dropped, so this method used fewer queries than the others.)"""
    study = _tpe_study(rng)
    shrunk = False
    while prob.remaining > 0:
        fails = [r for r in prob.records if r["failure"]]
        if not shrunk and fails and prob.remaining <= reserve:
            greedy_shrink(prob, min(fails, key=lambda r: r["magnitude"]), prob.remaining)
            shrunk = True
            continue
        _tpe_step(study, prob)


METHODS = {"grid": grid_search, "random": random_search, "tpe": tpe_search, "tpe_shrink": tpe_shrink_search}


# ---------------------------------------------------------------- experiment

def pick_targets(classifiers, per_class, seed, min_conf=0.9):
    """Defect wafers from the test lots that every classifier labels correctly with
    P(true) >= min_conf, which keeps borderline or doubtfully labelled wafers out."""
    maps, y, idx = eval_set(per_class=60, seed=seed)
    ok = np.ones(len(maps), bool)
    for clf in classifiers:
        pr = clf.proba(maps)
        ok &= (pr.argmax(1) == y) & (pr[np.arange(len(y)), y] >= min_conf)
    rng = np.random.default_rng(seed + 2)
    chosen = []
    for c in range(len(CLASSES) - 1):  # skip 'none'
        pool = np.flatnonzero(ok & (y == c))
        chosen.extend(rng.choice(pool, size=min(per_class, len(pool)), replace=False))
    return [(int(idx[i]), maps[i], int(y[i])) for i in sorted(chosen)]


CHECKPOINTS = (10, 20, 40)


def best_within(d, q):
    """Smallest failing magnitude among the first q queries; 4 (the maximum) if none."""
    hit = d[(d["query"] < q) & d["failure"]]
    return hit["magnitude"].min() if len(hit) else 4.0


def summarize(rec_df, budget):
    g = rec_df.groupby(["model", "method", "seed", "wafer_id"])
    per_wafer = g.apply(lambda d: pd.Series({
        "found": d["failure"].any(),
        "n_fail": d["failure"].sum(),
        "min_mag": d.loc[d["failure"], "magnitude"].min() if d["failure"].any() else np.nan,
        "first_q": d.loc[d["failure"], "query"].min() if d["failure"].any() else np.nan,
        "wrong_classes": d.loc[d["failure"], "pred"].nunique(),
        "invalid_share": 1 - d["valid"].mean(),
        "shrink_share": (d["source"] == "shrink").mean() if "source" in d else 0.0,
        **{f"best_at_{q}": best_within(d, q) for q in CHECKPOINTS if q <= budget},
    }), include_groups=False).reset_index()
    per_wafer["min_mag_or_cap"] = per_wafer["min_mag"].fillna(4.0)
    s = per_wafer.groupby(["model", "method", "seed"]).agg(
        wafers=("wafer_id", "size"),
        success_rate=("found", "mean"),
        mean_failures=("n_fail", "mean"),
        median_min_mag=("min_mag", "median"),
        mean_min_mag_or_cap=("min_mag_or_cap", "mean"),
        **{f"mean_best_at_{q}": (f"best_at_{q}", "mean") for q in CHECKPOINTS if q <= budget},
        median_first_query=("first_q", "median"),
        mean_wrong_classes=("wrong_classes", "mean"),
        invalid_share=("invalid_share", "mean"),
        shrink_share=("shrink_share", "mean"),
    ).reset_index()
    s["budget"] = budget
    return per_wafer, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0, help="model / split seed")
    ap.add_argument("--repeats", type=int, default=3, help="search repeats for random / tpe / tpe_shrink")
    ap.add_argument("--agent-repeats", type=int, default=1, help="search repeats for the agents (slow)")
    ap.add_argument("--per-class", type=int, default=4)
    ap.add_argument("--budget", type=int, default=40)
    ap.add_argument("--methods", default="grid,random,tpe,tpe_shrink")
    ap.add_argument("--models", default="svm,cnn", help="classifiers to search (classifiers.get_classifier names)")
    ap.add_argument("--target-models", default="svm,cnn",
                    help="classifiers that must all label a target wafer correctly with P(true) >= --min-conf")
    ap.add_argument("--occlusion", choices=wafer.OCCLUSION_MODES, default="remove")
    ap.add_argument("--min-conf", type=float, default=0.9)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    model_names = list(dict.fromkeys(args.models.split(",") + args.target_models.split(",")))
    classifiers = dict(zip(model_names, get_classifiers(model_names, args.seed)))
    targets = pick_targets([classifiers[n] for n in args.target_models.split(",")],
                           args.per_class, args.seed, args.min_conf)
    print(f"{len(targets)} target wafers ({args.occlusion} occlusion): "
          + ", ".join(f"{CLASSES[y]}" for _, _, y in targets))

    names = args.methods.split(",")
    methods = dict(METHODS)
    agents = [n for n in names if n.startswith("agent")]
    if agents:
        from agent import AgentSearcher, LocalLLM
        llm = LocalLLM()
        for n in agents:
            methods[n] = AgentSearcher(llm, version=n.split("_")[-1] if "_" in n else "v3")

    rows, calls = [], []
    for clf in [classifiers[n] for n in args.models.split(",")]:
        for name in names:
            repeats = 1 if name == "grid" else (args.agent_repeats if name in agents else args.repeats)
            for r in range(repeats):
                rng = np.random.default_rng(1000 * r + 7)
                t0 = time.time()
                for wid, m, y in targets:
                    prob = Problem(m, y, clf, args.budget, occl_mode=args.occlusion)
                    tw = time.time()
                    extra = methods[name](prob, rng) or {}
                    for rec in prob.records:
                        rows.append({"model": clf.name, "method": name, "seed": r, "wafer_id": wid,
                                     "true": y, **rec})
                    calls.append({"model": clf.name, "method": name, "seed": r, "wafer_id": wid,
                                  "seconds": time.time() - tw, **extra})
                dt = time.time() - t0
                done = [x for x in rows if x["model"] == clf.name and x["method"] == name and x["seed"] == r]
                found = len({x["wafer_id"] for x in done if x["failure"]})
                print(f"{clf.name:4s} {name:10s} repeat {r}: failures found on {found}/{len(targets)} wafers ({dt:.0f}s)")

    tag = f"_{args.tag}" if args.tag else ""
    rec_df = pd.DataFrame(rows)
    rec_df.to_csv(OUT / f"records_seed{args.seed}{tag}.csv", index=False)
    pd.DataFrame(calls).to_csv(OUT / f"calls_seed{args.seed}{tag}.csv", index=False)
    for n in agents:
        with open(OUT / f"agent_transcripts_seed{args.seed}{tag}_{n}.jsonl", "w", encoding="utf-8") as f:
            for t in methods[n].transcripts:
                f.write(json.dumps(t, ensure_ascii=False) + "\n")
    per_wafer, summary = summarize(rec_df, args.budget)
    per_wafer.to_csv(OUT / f"per_wafer_seed{args.seed}{tag}.csv", index=False)
    summary.to_csv(OUT / f"summary_seed{args.seed}{tag}.csv", index=False)
    print(summary.groupby(["model", "method"]).mean(numeric_only=True).round(3).to_string())


if __name__ == "__main__":
    main()
