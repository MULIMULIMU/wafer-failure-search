"""Search for perturbations that make a classifier mislabel a wafer.

Every method gets the same budget of classifier queries per wafer:
  grid        coarse grid over all knobs, smallest perturbation first
  random      uniform samples from the search space
  tpe         Bayesian-style optimisation (Optuna TPE) on a penalty objective
  tpe_shrink  TPE, then the greedy shrink tool on its best failure (control for agent_v3)
  agent_v2    an LLM proposes batches of perturbations after seeing earlier results
  agent_v3    the same, plus a shrink tool it can call on a failure (agent.py)
  agent_v3p   agent_v3 after four fixed probe queries
  agent_hybrid  the agent proposes the first 10 queries, TPE refines the remaining 30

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

v4 (formal experiment):
- targets: 8 wafers per defect class plus 16 defect-free ('none') wafers, chosen once by the
  reference model(s) and reused for every model, so repaired models are tested on the same wafers;
  a model that already gets a target wrong without perturbation is flagged (clean_correct=False)
  and left out of its search statistics
- three failure types: escape (defect -> none), misclass (defect -> other defect),
  overkill (none -> defect); reported as absolute wafer counts and as shares
- gated models may abstain (send the map to a person); an abstained query is never a failure
- cap-free metrics: share of wafers with a valid failure of magnitude <= m within q queries
- cost per valid failure (queries, seconds); a run_config.json next to the results

Later additions: --budget larger than 40 for the budget sweep (budget_sweep.py), and --target-set 2
for a second batch of targets that does not overlap with the original one (replication).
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
from runlog import RunConfig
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


NONE = wafer.CLASS_TO_ID["none"]


def failure_type(y, pred):
    if pred == y:
        return ""
    if y == NONE:
        return "overkill"
    return "escape" if pred == NONE else "misclass"


class Problem:
    """One wafer, one classifier, a fixed query budget. evaluate() spends budget.
    The unperturbed map is checked once for free (clean_correct); it is not a query."""

    def __init__(self, m, y, clf, budget, noise_seed=0, occl_mode="remove"):
        self.m, self.y, self.clf, self.budget = m, y, clf, budget
        self.noise_seed, self.occl_mode = noise_seed, occl_mode
        self.records = []
        proba, abstain = _decide(clf, [m])
        self.clean_correct = bool(proba[0].argmax() == y or abstain[0])

    @property
    def remaining(self):
        return self.budget - len(self.records)

    def evaluate(self, params_list, source="search"):
        params_list = [clip_params(p) for p in params_list][: self.remaining]
        if not params_list:
            return []
        perts = [wafer.apply(self.m, {**p, "occl_mode": self.occl_mode}, seed=self.noise_seed) for p in params_list]
        proba, abstain = _decide(self.clf, perts)
        new = []
        for p, pert, pr, ab in zip(params_list, perts, proba, abstain):
            other = np.delete(pr, self.y)
            rec = dict(p)
            rec.update(wafer.validity(self.m, pert, label=self.y))
            rec.update({
                "query": len(self.records),
                "source": source,
                "occl_mode": self.occl_mode,
                "magnitude": wafer.magnitude(p),
                "pred": int(pr.argmax()),
                "p_true": float(pr[self.y]),
                "margin": float(pr[self.y] - other.max()),
                "abstained": bool(ab),
            })
            wrong = rec["valid"] and not ab and rec["pred"] != self.y
            rec["failure"] = bool(wrong)
            rec["failure_type"] = failure_type(self.y, rec["pred"]) if wrong else ""
            self.records.append(rec)
            new.append(rec)
        return new


def _decide(clf, maps):
    if hasattr(clf, "decide"):
        return clf.decide(maps)
    return clf.proba(maps), np.zeros(len(maps), bool)


def penalty_objective(rec):
    """Small is good: first push the margin below zero, then shrink the perturbation.
    A query the model abstained on is not a failure, so it scores as a near miss."""
    if not rec["valid"]:
        return 3.0
    margin = max(rec["margin"], 0.1) if rec.get("abstained") else rec["margin"]
    return rec["magnitude"] / 4 + 2.0 * max(margin + 0.02, 0.0)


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

def draw_targets(ok, y, per_class, n_none, seed, target_set=1):
    """Positions of the chosen targets among the candidates: per_class of each defect class plus
    n_none defect-free ones, drawn from the candidates marked ok. Set 1 is the original draw;
    set 2 is drawn the same way from the candidates that set 1 left over, so the two sets do not
    overlap (a second, independent batch for replicating a result)."""
    chosen, used = [], set()
    for k in range(1, target_set + 1):
        rng = np.random.default_rng(seed + 2 + 1000 * (k - 1))
        chosen = []
        for c in range(len(CLASSES)):
            pool = np.array([i for i in np.flatnonzero(ok & (y == c)) if i not in used], dtype=int)
            n = n_none if c == NONE else per_class
            chosen.extend(rng.choice(pool, size=min(n, len(pool)), replace=False))
        used.update(int(i) for i in chosen)
    return sorted(int(i) for i in chosen)


def pick_targets(classifiers, per_class, n_none, seed, min_conf=0.9, target_set=1):
    """Wafers from the test lots that every reference classifier labels correctly with
    P(true) >= min_conf (keeps borderline or doubtfully labelled wafers out):
    per_class wafers of each defect class plus n_none defect-free wafers."""
    maps, y, idx = eval_set(per_class=60, seed=seed)
    ok = np.ones(len(maps), bool)
    for clf in classifiers:
        pr = clf.proba(maps)
        ok &= (pr.argmax(1) == y) & (pr[np.arange(len(y)), y] >= min_conf)
    return [(int(idx[i]), maps[i], int(y[i])) for i in draw_targets(ok, y, per_class, n_none, seed, target_set)]


CHECKPOINTS = (10, 20, 40)
MAG_LEVELS = (0.5, 1.0, 2.0)
FAILURE_TYPES = ("escape", "misclass", "overkill")


def best_within(d, q):
    """Smallest failing magnitude among the first q queries; 4 (the maximum) if none.
    Kept for reference only: the 4 is arbitrary, so it is not a headline number."""
    hit = d[(d["query"] < q) & d["failure"]]
    return hit["magnitude"].min() if len(hit) else 4.0


def _per_wafer(d, budget):
    f = d[d["failure"]]
    row = {
        "found": len(f) > 0,
        "n_fail": len(f),
        "min_mag": f["magnitude"].min() if len(f) else np.nan,
        "first_q": f["query"].min() if len(f) else np.nan,
        "wrong_classes": f["pred"].nunique(),
        "invalid_share": 1 - d["valid"].mean(),
        "abstain_share": d["abstained"].mean() if "abstained" in d else 0.0,
        "shrink_share": (d["source"] == "shrink").mean() if "source" in d else 0.0,
        "best_at_budget": best_within(d, budget),
    }
    for t in FAILURE_TYPES:
        row[f"has_{t}"] = bool((f["failure_type"] == t).any()) if "failure_type" in f else False
    for m in MAG_LEVELS:  # cap-free: was a failure of magnitude <= m found within q queries?
        for q in CHECKPOINTS:
            if q <= budget:
                row[f"le{m:g}_q{q}"] = bool(((f["magnitude"] <= m) & (f["query"] < q)).any())
    return pd.Series(row)


def summarize(rec_df, budget, clean=None):
    """Per-wafer table and per-run summary. `clean` (model, method, seed, wafer_id,
    clean_correct) removes wafers the model already gets wrong unperturbed."""
    keys = ["model", "method", "seed", "wafer_id"]
    per_wafer = rec_df.groupby(keys).apply(lambda d: _per_wafer(d, budget), include_groups=False).reset_index()
    per_wafer["true"] = per_wafer["wafer_id"].map(rec_df.groupby("wafer_id")["true"].first())
    per_wafer["is_none"] = per_wafer["true"] == NONE
    if clean is not None and "clean_correct" in clean:
        per_wafer = per_wafer.merge(clean[keys + ["clean_correct"]], on=keys, how="left")
        per_wafer["clean_correct"] = per_wafer["clean_correct"].fillna(True).astype(bool)
    else:
        per_wafer["clean_correct"] = True
    ok = per_wafer[per_wafer["clean_correct"]]
    failures = rec_df[rec_df["failure"]].merge(ok[keys], on=keys)

    rows = []
    for k, g in ok.groupby(["model", "method", "seed"]):
        fk = failures[(failures["model"] == k[0]) & (failures["method"] == k[1]) & (failures["seed"] == k[2])]
        allk = per_wafer[(per_wafer["model"] == k[0]) & (per_wafer["method"] == k[1]) & (per_wafer["seed"] == k[2])]
        defect, nonew = g[~g["is_none"]], g[g["is_none"]]
        row = dict(zip(["model", "method", "seed"], k))
        row.update({
            "targets_defect": len(defect),
            "targets_none": len(nonew),
            "clean_errors": int((~allk["clean_correct"]).sum()),
            "found_rate_defect": defect["found"].mean() if len(defect) else np.nan,
            "found_rate_none": nonew["found"].mean() if len(nonew) else np.nan,
            "median_min_mag": g["min_mag"].median(),
            "invalid_share": g["invalid_share"].mean(),
            "abstain_share": g["abstain_share"].mean(),
            "shrink_share": g["shrink_share"].mean(),
        })
        for t in FAILURE_TYPES:  # absolute counts (wafers) and shares of all valid failures
            row[f"wafers_with_{t}"] = int(g[f"has_{t}"].sum())
            row[f"share_{t}"] = (fk["failure_type"] == t).mean() if len(fk) else np.nan
        for m in MAG_LEVELS:
            for q in CHECKPOINTS:
                if q <= budget:
                    row[f"le{m:g}_q{q}"] = g[f"le{m:g}_q{q}"].mean()
        row["mean_best_or_cap"] = g["best_at_budget"].mean()  # reference only (arbitrary cap of 4)
        rows.append(row)
    s = pd.DataFrame(rows)
    s["budget"] = budget
    return per_wafer, s


def cost_table(rec_df, calls):
    """Cost per valid failure: classifier queries, wall-clock seconds and (agents) tokens."""
    g = rec_df.groupby(["model", "method"])
    t = pd.DataFrame({"queries": g.size(), "valid_failures": g["failure"].sum()})
    c = calls.groupby(["model", "method"])
    t["seconds"] = c["seconds"].sum()
    if "tokens_out" in calls:
        t["tokens"] = c["tokens_in"].sum() + c["tokens_out"].sum()
    denom = t["valid_failures"].replace(0, np.nan)
    t["queries_per_failure"] = t["queries"] / denom
    t["seconds_per_failure"] = t["seconds"] / denom
    if "tokens" in t:
        t["tokens_per_failure"] = t["tokens"] / denom
    return t.reset_index()


def rule_table(rec_df):
    """How many queries each validity rule rejected (which rule does the work)."""
    inv = rec_df[~rec_df["valid"]]
    if inv.empty:
        return pd.DataFrame(columns=["model", "method", "invalid_by", "queries"])
    return inv.groupby(["model", "method", "invalid_by"]).size().rename("queries").reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0, help="data split seed")
    ap.add_argument("--repeats", type=int, default=3, help="search repeats for random / tpe / tpe_shrink")
    ap.add_argument("--agent-repeats", type=int, default=1, help="search repeats for the agents (slow)")
    ap.add_argument("--per-class", type=int, default=8, help="target wafers per defect class")
    ap.add_argument("--n-none", type=int, default=16, help="defect-free target wafers")
    ap.add_argument("--budget", type=int, default=40)
    ap.add_argument("--methods", default="grid,random,tpe,tpe_shrink")
    ap.add_argument("--models", default="svm,cnn", help="classifiers to search (classifiers.get_classifier names)")
    ap.add_argument("--target-models", default="cnn",
                    help="classifiers that must all label a target wafer correctly with P(true) >= --min-conf")
    ap.add_argument("--occlusion", choices=wafer.OCCLUSION_MODES, default="remove")
    ap.add_argument("--min-conf", type=float, default=0.9)
    ap.add_argument("--target-set", type=int, choices=[1, 2], default=1,
                    help="1: the original targets; 2: a second batch chosen by the same rule that does not overlap with them")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    tag = f"_{args.tag}" if args.tag else ""
    rc = RunConfig(OUT / f"run_config_seed{args.seed}{tag}.json", args)

    model_names = list(dict.fromkeys(args.models.split(",") + args.target_models.split(",")))
    classifiers = dict(zip(model_names, get_classifiers(model_names, args.seed)))
    targets = pick_targets([classifiers[n] for n in args.target_models.split(",")],
                           args.per_class, args.n_none, args.seed, args.min_conf, args.target_set)
    counts = pd.Series([CLASSES[y] for _, _, y in targets]).value_counts().to_dict()
    print(f"{len(targets)} target wafers ({args.occlusion} occlusion): {counts}", flush=True)

    names = args.methods.split(",")
    methods = dict(METHODS)
    agents = [n for n in names if n.startswith("agent")]
    if agents:
        from agent import AgentSearcher, HybridSearcher, LocalLLM
        llm = LocalLLM()
        for n in agents:
            v = n.split("_", 1)[1] if "_" in n else "v3"
            methods[n] = HybridSearcher(AgentSearcher(llm, "v2")) if v == "hybrid" else AgentSearcher(llm, version=v)

    rows, calls = [], []
    for clf in [classifiers[n] for n in args.models.split(",")]:
        for name in names:
            repeats = 1 if name == "grid" else (args.agent_repeats if name in agents else args.repeats)
            for r in range(repeats):
                rng = np.random.default_rng(1000 * r + 7)
                t0 = time.time()
                for wid, m, y in targets:
                    tw = time.time()
                    prob = Problem(m, y, clf, args.budget, occl_mode=args.occlusion)
                    prob.meta = {"model": clf.name, "method": name, "seed": r, "wafer_id": wid, "true": y}
                    extra = methods[name](prob, rng) or {}
                    for rec in prob.records:
                        rows.append({"model": clf.name, "method": name, "seed": r, "wafer_id": wid,
                                     "true": y, **rec})
                    calls.append({"model": clf.name, "method": name, "seed": r, "wafer_id": wid,
                                  "clean_correct": prob.clean_correct, "seconds": time.time() - tw, **extra})
                done = [x for x in rows if x["model"] == clf.name and x["method"] == name and x["seed"] == r]
                found = len({x["wafer_id"] for x in done if x["failure"]})
                print(f"{clf.name:18s} {name:10s} repeat {r}: failures found on {found}/{len(targets)} wafers "
                      f"({time.time() - t0:.0f}s)", flush=True)

    rec_df, calls_df = pd.DataFrame(rows), pd.DataFrame(calls)
    rec_df.to_csv(OUT / f"records_seed{args.seed}{tag}.csv", index=False)
    calls_df.to_csv(OUT / f"calls_seed{args.seed}{tag}.csv", index=False)
    for n in agents:
        with open(OUT / f"agent_transcripts_seed{args.seed}{tag}_{n}.jsonl", "w", encoding="utf-8") as f:
            for t in methods[n].transcripts:
                f.write(json.dumps(t, ensure_ascii=False) + "\n")
        with open(OUT / f"agent_steps_seed{args.seed}{tag}_{n}.jsonl", "w", encoding="utf-8") as f:
            for t in methods[n].steps:
                f.write(json.dumps(t, ensure_ascii=False, default=float) + "\n")
    per_wafer, summary = summarize(rec_df, args.budget, calls_df)
    per_wafer.to_csv(OUT / f"per_wafer_seed{args.seed}{tag}.csv", index=False)
    summary.to_csv(OUT / f"summary_seed{args.seed}{tag}.csv", index=False)
    cost = cost_table(rec_df, calls_df)
    cost.to_csv(OUT / f"cost_seed{args.seed}{tag}.csv", index=False)
    rule_table(rec_df).to_csv(OUT / f"rules_seed{args.seed}{tag}.csv", index=False)
    rc.save(targets=[{"wafer_id": w, "label": CLASSES[y]} for w, _, y in targets],
            outputs=[f"{p}_seed{args.seed}{tag}.csv" for p in ("records", "calls", "per_wafer", "summary", "cost", "rules")])
    cols = ["found_rate_defect", "found_rate_none", "median_min_mag", "wafers_with_escape", "wafers_with_misclass",
            "wafers_with_overkill", "le1_q40", "clean_errors"]
    print(summary.groupby(["model", "method"])[cols].mean().round(3).to_string())
    print(cost.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
