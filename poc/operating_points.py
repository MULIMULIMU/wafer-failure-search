"""Operating-point analyses (v4.1 plan, A2-A4): ROC, uncertainty under shift, combined review trigger.

  python operating_points.py cache --models svm,cnn,cnn_m1,...
      logits (CNN) / probabilities (SVM) on the test-lot evaluation set for every perturbation
      setting, and on the validation set for the clean and the three stress conditions; MC-dropout
      samples for the CNNs. -> results/analysis/cache_{test,val}.npz
  python operating_points.py cache --models cnn_augmix_all,... --tag augmix
      add models later without recomputing the others -> cache_{test,val}_augmix.npz, on the same
      wafers and perturbations; every analysis below reads the main cache and all tagged ones
  python operating_points.py roc
      defect vs defect-free ROC per model and condition: AUC and the escape rate at the operating
      point with a 5% false-alarm rate (spec S3a). -> results/analysis/roc.csv
  python operating_points.py uncertainty
      how well each uncertainty signal ranks wrong answers above right ones (error-detection AUROC),
      on validation and test, under each condition; the signal for the review trigger is chosen on
      validation only, once: reruns with more models keep it (--rechoose to choose again).
      -> results/analysis/uncertainty.csv, uncertainty_choice.json
  python operating_points.py trigger
      combined review trigger (CNN and SVM disagree, or CNN uncertainty high) with the review share
      fixed at 10% per condition (spec S3b), against the classifier-only gate and random deferral at
      the same share. -> results/analysis/trigger.csv, trigger_per_wafer.csv
  python operating_points.py trigger --signal msp --tag msp
      the same with the CNN top probability, as the S3b text says (spec_check reads this one)
      -> trigger_msp.csv, trigger_per_wafer_msp.csv
"""
import argparse
import json
import re
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts run with python -I

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.metrics import roc_auc_score

import wafer
from classifiers import CNNClassifier, DenoisedClassifier, get_classifiers
from feasibility import SWEEPS, perturb_all, val_set
from robustness_grid import eval_set
from runlog import RunConfig
from wafer import ROOT

OUT = ROOT / "results" / "analysis"
NONE = wafer.CLASS_TO_ID["none"]
STRESS = [("coarsen", 2), ("p_drop", 0.2), ("occl_remove", 0.2)]
VAL_CONDITIONS = [("p_add", 0)] + STRESS
MC_PASSES = 20
SINGLE_SIGNALS = ["msp", "entropy", "energy", "temperature", "mc_msp", "mc_mi"]


def key(*parts):
    return "|".join(str(p) for p in parts)


def family(name):
    return re.sub(r"_m\d+(?=$|_)", "", name)


# ---------------------------------------------------------------- cache

def cache(args):
    OUT.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    if args.tag:
        main = json.loads((OUT / "run_config_cache.json").read_text(encoding="utf-8"))["args"]
        if (main["per_class"], main["seed"]) != (args.per_class, args.seed):
            sys.exit(f"a tagged cache must use the main cache's wafers: --per-class {main['per_class']} --seed {main['seed']}")
    rc = RunConfig(OUT / f"run_config_cache{suffix}.json", args)
    clfs = get_classifiers(args.models.split(","), args.seed)
    sets = {"test": eval_set(args.per_class, args.seed)[:2], "val": val_set(args.seed)}
    for split, (maps, y) in sets.items():
        conds = [(k, lv) for k, levels in SWEEPS.items() for lv in levels] if split == "test" else VAL_CONDITIONS
        centers = np.random.default_rng(args.seed).uniform(0, 360, size=len(maps))
        store = {"y": np.asarray(y)}
        for knob, level in conds:
            pert = perturb_all(maps, knob, level, centers)
            inputs = {}  # preprocessing shared by every CNN (one entry per denoising setting)
            for clf in clfs:
                if clf.name == "svm":
                    store[key(clf.name, knob, level, "proba")] = clf.proba(pert).astype(np.float32)
                    continue
                net, k = (clf.base, clf.min_size) if isinstance(clf, DenoisedClassifier) else (clf, 1)
                if k not in inputs:
                    inputs[k] = CNNClassifier.inputs([wafer.remove_small_clusters(m, k) for m in pert])
                X = inputs[k]
                store[key(clf.name, knob, level, "logits")] = net.logits(X=X).astype(np.float32)
                if (knob, level) in VAL_CONDITIONS:
                    mc = np.stack([softmax(net.logits(X=X, mc_dropout=True), 1) for _ in range(MC_PASSES)])
                    store[key(clf.name, knob, level, "mc_mean")] = mc.mean(0).astype(np.float32)
                    store[key(clf.name, knob, level, "mc_mi")] = _mutual_information(mc).astype(np.float32)
            print(f"{split}: {knob} {level} done", flush=True)
        np.savez_compressed(OUT / f"cache_{split}{suffix}.npz", **store)
    rc.save(models=[c.name for c in clfs], outputs=[f"cache_test{suffix}.npz", f"cache_val{suffix}.npz"])


def _entropy(p):
    return -(p * np.log(np.clip(p, 1e-12, 1))).sum(-1)


def _mutual_information(samples):
    """samples: (passes or members, n, classes). Entropy of the mean minus mean entropy."""
    return _entropy(samples.mean(0)) - _entropy(samples).mean(0)


def load(split):
    """The main cache plus the tagged ones (cache --tag), which must be on the same wafers."""
    store = {}
    for path in sorted(OUT.glob(f"cache_{split}*.npz")):  # cache_test.npz sorts before cache_test_<tag>.npz
        z = np.load(path)
        if "y" in store and not np.array_equal(store["y"], z["y"]):
            raise ValueError(f"{path.name} was built on different wafers than the main cache")
        store.update({k: z[k] for k in z.files})
    return store


def models_in(store):
    return sorted({k.split("|")[0] for k in store if "|" in k})


def proba_of(store, model, knob, level):
    if model == "svm":
        return store[key(model, knob, level, "proba")]
    return softmax(store[key(model, knob, level, "logits")], 1)


# ---------------------------------------------------------------- A2 ROC

def roc_rows(store, models, conditions, fa=0.05):
    y = store["y"]
    defect = y != NONE
    rows = []
    for m in models:
        for knob, level in conditions:
            p = proba_of(store, m, knob, level)
            score = 1 - p[:, NONE]  # P(defect)
            thr = np.quantile(score[~defect], 1 - fa)  # flag the top fa share of defect-free wafers
            rows.append({"model": m, "family": family(m), "knob": knob, "level": level,
                         "auc": roc_auc_score(defect, score),
                         "false_alarm": float((score[~defect] > thr).mean()),
                         "escape_at_fa": float((score[defect] <= thr).mean()),
                         "escape_default": float((p[defect].argmax(1) == NONE).mean()),
                         "false_alarm_default": float((p[~defect].argmax(1) != NONE).mean())})
    return pd.DataFrame(rows)


def roc(args):
    store = load("test")
    # levels are kept as the strings used in the cache keys
    conds = sorted({tuple(k.split("|")[1:3]) for k in store if "|" in k})
    df = roc_rows(store, models_in(store), conds, args.fa)
    df["level"] = df["level"].astype(float)
    df.to_csv(OUT / "roc.csv", index=False)
    main = {(k, float(lv)) for k, lv in [("p_add", 0)] + STRESS}
    show = df[[(k, lv) in main for k, lv in zip(df["knob"], df["level"])]]
    print(show.groupby(["family", "knob", "level"])[["auc", "escape_at_fa", "escape_default"]].mean().round(3).to_string())


# ---------------------------------------------------------------- A3 uncertainty

def fit_temperature(logits, y):
    def nll(t):
        return -np.log(np.clip(softmax(logits / t, 1)[np.arange(len(y)), y], 1e-12, 1)).mean()
    return float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)


def signals(store, model, knob, level, temperature):
    """Uncertainty scores: larger = less certain."""
    z = store[key(model, knob, level, "logits")]
    p = softmax(z, 1)
    out = {"msp": 1 - p.max(1), "entropy": _entropy(p), "energy": -logsumexp(z, 1),
           "temperature": 1 - softmax(z / temperature, 1).max(1)}
    mk = key(model, knob, level, "mc_mean")
    if mk in store:
        out["mc_msp"] = 1 - store[mk].max(1)
        out["mc_mi"] = store[key(model, knob, level, "mc_mi")]
    return out, p.argmax(1)


def uncertainty(args):
    rows = []
    temps = {}
    val = load("val")
    for m in [m for m in models_in(val) if m != "svm"]:
        temps[m] = fit_temperature(val[key(m, "p_add", 0, "logits")], val["y"])
    for split in ("val", "test"):
        store = load(split)
        y = store["y"]
        for m in [m for m in models_in(store) if m != "svm"]:
            for knob, level in VAL_CONDITIONS:
                sig, pred = signals(store, m, knob, level, temps[m])
                err = pred != y
                for name, u in sig.items():
                    rows.append({"split": split, "model": m, "family": family(m), "knob": knob, "level": level,
                                 "signal": name, "error_auroc": roc_auc_score(err, u) if err.any() and (~err).any() else np.nan})
        # deep ensembles: the three model seeds of each family
        fams = {}
        for m in models_in(store):
            if m != "svm":
                fams.setdefault(family(m), []).append(m)
        for f, members in fams.items():
            if len(members) < 2:
                continue
            for knob, level in VAL_CONDITIONS:
                ps = np.stack([proba_of(store, m, knob, level) for m in members])
                mean = ps.mean(0)
                err = mean.argmax(1) != y
                for name, u in {"ensemble_msp": 1 - mean.max(1), "ensemble_mi": _mutual_information(ps)}.items():
                    rows.append({"split": split, "model": f"{f}[ensemble]", "family": f, "knob": knob, "level": level,
                                 "signal": name, "error_auroc": roc_auc_score(err, u)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "uncertainty.csv", index=False)
    stress = df[df.apply(lambda r: (r["knob"], r["level"]) in STRESS, axis=1)]
    table = stress.groupby(["split", "signal"])["error_auroc"].mean().unstack(0).round(3)
    print(table.to_string())
    # the review trigger uses one single-model signal, chosen on validation data only, and only once:
    # models added to the cache later do not change it
    single = stress[(stress["split"] == "val") & stress["signal"].isin(SINGLE_SIGNALS)]
    best = single.groupby("signal")["error_auroc"].mean().idxmax()
    path = OUT / "uncertainty_choice.json"
    choice = best if args.rechoose or not path.exists() else json.loads(path.read_text())["signal"]
    path.write_text(json.dumps({"signal": choice, "temperatures": temps}, indent=1))
    print(f"review-trigger signal: {choice} "
          f"(best on validation over the current models, mean error AUROC over the stress conditions: {best})")


# ---------------------------------------------------------------- A4 trigger

def review_sets(u, disagree, share, rng=None):
    """Indices sent to review at a total share: all disagreements first (combined trigger), then the
    most uncertain of the rest. Returns (combined, classifier_only, random) boolean masks and whether
    the combined trigger could stay within the share."""
    n = len(u)
    k = int(round(share * n))
    order = np.argsort(-u)
    gate = np.zeros(n, bool)
    gate[order[:k]] = True
    combined = disagree.copy()
    feasible = combined.sum() <= k
    if feasible:
        rest = [i for i in order if not combined[i]][: k - combined.sum()]
        combined[rest] = True
    rand = np.zeros(n, bool)
    if rng is not None:
        rand[rng.choice(n, size=k, replace=False)] = True
    return combined, gate, rand, feasible


def _escape(pred, y, review):
    auto_def = (y != NONE) & ~review
    return float(((pred == NONE) & auto_def).sum() / max(auto_def.sum(), 1))


def trigger(args):
    choice = json.loads((OUT / "uncertainty_choice.json").read_text())
    signal = args.signal or choice["signal"]
    store = load("test")
    y = store["y"]
    rows, per_wafer = [], []
    for m in [m for m in models_in(store) if m != "svm"]:
        for knob, level in STRESS + [("p_add", 0)]:
            # random deferral draws depend on the model and condition only, so adding models leaves other rows unchanged
            rng = np.random.default_rng([args.seed, zlib.crc32(key(m, knob, level).encode())])
            sig, pred = signals(store, m, knob, level, choice["temperatures"].get(m, 1.0))
            u = sig[signal] if signal in sig else sig["msp"]
            svm_pred = proba_of(store, "svm", knob, level).argmax(1)
            disagree = pred != svm_pred
            combined, gate, _, feasible = review_sets(u, disagree, args.share)
            rand_escapes = [_escape(pred, y, review_sets(u, disagree, args.share, rng)[2]) for _ in range(20)]
            esc_c = _escape(pred, y, combined) if feasible else np.nan
            rows.append({"model": m, "family": family(m), "knob": knob, "level": level, "signal": signal,
                         "disagreement_share": float(disagree.mean()), "feasible": bool(feasible),
                         "review_share_combined": float(combined.mean()) if feasible else float(disagree.mean()),
                         "escape_combined": esc_c, "escape_gate": _escape(pred, y, gate),
                         "escape_random": float(np.mean(rand_escapes)), "escape_no_review": _escape(pred, y, np.zeros(len(y), bool)),
                         "S3b_pass": bool(feasible and esc_c <= args.max_escape)})
            defect = np.flatnonzero(y != NONE)
            for i in defect:
                per_wafer.append({"model": m, "knob": knob, "level": level, "wafer": int(i),
                                  "escape_combined": bool(feasible and not combined[i] and pred[i] == NONE),
                                  "escape_gate": bool(not gate[i] and pred[i] == NONE)})
    df = pd.DataFrame(rows)
    suffix = f"_{args.tag}" if args.tag else ""
    df.to_csv(OUT / f"trigger{suffix}.csv", index=False)
    pd.DataFrame(per_wafer).to_csv(OUT / f"trigger_per_wafer{suffix}.csv", index=False)
    cols = ["disagreement_share", "escape_no_review", "escape_random", "escape_gate", "escape_combined"]
    print(df.groupby(["family", "knob", "level"])[cols].mean().round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cache")
    c.add_argument("--models", required=True)
    c.add_argument("--per-class", type=int, default=150)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--tag", default="", help="write a separate cache that adds these models to the main one")
    r = sub.add_parser("roc")
    r.add_argument("--fa", type=float, default=0.05)
    u = sub.add_parser("uncertainty")
    u.add_argument("--rechoose", action="store_true", help="choose the review-trigger signal again")
    t = sub.add_parser("trigger")
    t.add_argument("--share", type=float, default=0.10)
    t.add_argument("--max-escape", type=float, default=0.05)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--signal", default="", help="CNN uncertainty signal (default: the one chosen on validation)")
    t.add_argument("--tag", default="", help="suffix for the output files")
    args = ap.parse_args()
    {"cache": cache, "roc": roc, "uncertainty": uncertainty, "trigger": trigger}[args.cmd](args)


if __name__ == "__main__":
    main()
