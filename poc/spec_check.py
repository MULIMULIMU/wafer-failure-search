"""Judge every model against the frozen test specification (regression/test_spec.json).

  python spec_check.py --models cnn,cnn_m1,...,cnn_aug_all,... [--rows r1,r1_ew] [--search r3_remove]
  (--rows and --search take several tags, e.g. --rows r1,r1_ew,r1_augmix --search r3_remove,r3_augmix)

Sources:
  S1        clean test macro-F1 (results/baselines, results/training) vs the baseline family mean
  S2,S4,S5  robustness rows (robustness_v4.py), default argmax decision
  S3a       results/analysis/roc.csv (ROC-tuned threshold at 5% false alarm)
  S3b       results/analysis/trigger_msp.csv (combined trigger, review share fixed at 10%, with the
            CNN top probability as the spec text says; before 10-25 the entropy version was read)
  S6        results/regression/<model>.json (clean-set accuracy; regressions once a model is accepted)
  S7        results/analysis/gap_<prefix>.csv (method level: plain augmentation, AugMix when present)
  S8        search summary: TPE+shrink found rate on defect targets vs the baseline family
Output: results/spec/spec_table.csv (one row per model and check) and spec_summary.csv.
With --name <name> the two files are spec_table_<name>.csv and spec_summary_<name>.csv: a table of
its own for another group of models (the larger network), judged against the same limits; the
main table is left as it is and the S7 rows, which belong to a training method, stay in it.
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts run with python -I

import numpy as np
import pandas as pd

from wafer import ROOT

OUT = ROOT / "results" / "spec"
SPEC = ROOT / "regression" / "test_spec.json"
BASELINE_FAMILY = ["cnn", "cnn_m1", "cnn_m2"]
GAP_METHODS = {"plain augmentation": "cnn_aug", "AugMix": "cnn_augmix"}  # S7 is judged per training method


def family(name):
    return re.sub(r"_m\d+(?=$|_)", "", name)


def clean_f1(model):
    """Macro-F1 on the same test rows the models were scored on after training (split_seed0, test,
    used). Training records are used when they exist; other variants (e.g. denoised) are evaluated
    here once and cached."""
    if model == "cnn":
        return json.loads((ROOT / "results" / "baselines" / "metrics_seed0.json").read_text())["cnn"]["macro_f1"]
    path = ROOT / "results" / "training" / f"{model}.json"
    if path.exists():
        return json.loads(path.read_text())["macro_f1"]
    cache = OUT / "clean_f1_cache.json"
    known = json.loads(cache.read_text()) if cache.exists() else {}
    if model not in known:
        import wafer
        from classifiers import get_classifier
        from sklearn.metrics import f1_score
        maps, meta = wafer.load_processed()
        split = pd.read_csv(wafer.PROCESSED / "split_seed0.csv")
        idx = np.flatnonzero((split["split"] == "test") & split["used"])
        pred = get_classifier(model).proba([maps[i] for i in idx]).argmax(1)
        known[model] = float(f1_score(meta["y"].to_numpy()[idx], pred, average="macro"))
        OUT.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(known, indent=1))
    return known[model]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--rows", default="r1,r1_ew")
    ap.add_argument("--search", default="r3_remove")
    ap.add_argument("--name", default="", help="write spec_table_<name>.csv and spec_summary_<name>.csv instead")
    args = ap.parse_args()
    suffix = f"_{args.name}" if args.name else ""
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    rows = pd.concat([pd.read_csv(ROOT / "results" / "robustness_v4" / f"{t}_rows.csv") for t in args.rows.split(",")])
    rows = rows.drop_duplicates(["model", "knob", "level"]).set_index(["model", "knob", "level"])
    roc = pd.read_csv(ROOT / "results" / "analysis" / "roc.csv").set_index(["model", "knob", "level"])
    trig = pd.read_csv(ROOT / "results" / "analysis" / "trigger_msp.csv").set_index(["model", "knob", "level"])
    search = pd.concat([pd.read_csv(ROOT / "results" / "search" / f"summary_seed0_{t}.csv") for t in args.search.split(",")])
    search = search.drop_duplicates(["model", "method", "seed"])
    found = search[search["method"] == "tpe_shrink"].groupby("model")["found_rate_defect"].mean()

    base_f1 = np.mean([clean_f1(m) for m in BASELINE_FAMILY])
    base_found = found.reindex(BASELINE_FAMILY).mean()
    out = []

    def add(model, sid, what, value, op, limit, level="shall"):
        if value is None or (isinstance(value, float) and np.isnan(value)):
            result = "N/A"
        else:
            ok = value >= limit if op == ">=" else value <= limit
            result = "PASS" if ok else "FAIL"
        out.append({"model": model, "family": family(model), "id": sid, "level": level, "check": what,
                    "value": None if result == "N/A" else round(float(value), 4), "limit": f"{op} {limit}", "result": result})

    for m in args.models.split(","):
        add(m, "S1", "clean test macro-F1", clean_f1(m), ">=", round(base_f1 - spec["S1"]["max_drop"], 4))
        s = spec["S2"]
        add(m, "S2", "macro-F1 at coarsen 2", rows["macro_f1"].get((m, "coarsen", 2.0)), ">=", s["min"])
        s = spec["S3a"]
        for knob, level in s["conditions"]:
            add(m, "S3a", f"escape at 5% false alarm, {knob} {level}",
                roc["escape_at_fa"].get((m, knob, float(level))), "<=", s["max_escape"])
        s = spec["S3b"]
        for knob, level in s["conditions"]:
            r = trig.loc[(m, knob, float(level))] if (m, knob, float(level)) in trig.index else None
            if r is None:
                add(m, "S3b", f"combined trigger, {knob} {level}", None, "<=", s["max_escape"])
            elif not r["feasible"]:
                out.append({"model": m, "family": family(m), "id": "S3b", "level": "shall",
                            "check": f"combined trigger, {knob} {level}: SVM disagreement alone {r['disagreement_share']:.3f} > 10%",
                            "value": round(float(r["disagreement_share"]), 4), "limit": "<= 0.1 review", "result": "FAIL"})
            else:
                add(m, "S3b", f"combined trigger escape (10% review), {knob} {level}", r["escape_combined"], "<=", s["max_escape"])
        s = spec["S4"]
        add(m, "S4", "Near-full F1 at local test escape 20%", rows["f1_Near-full"].get((m, "occl_pass", 0.2)), ">=", s["min"])
        s = spec["S5"]
        for knob, level in s["conditions"]:
            add(m, "S5", f"overkill rate, {knob} {level}", rows["overkill_rate"].get((m, knob, float(level))), "<=", s["max"])
        reg = ROOT / "results" / "regression" / f"{m}.json"
        acc = json.loads(reg.read_text())["clean_accuracy"] if reg.exists() else None
        add(m, "S6", "regression suite: clean-set accuracy (first accepted model: clean set only)", acc, ">=",
            spec["S6"]["clean_accuracy"]["min"])
        drop = (base_found - found[m]) * 100 if m in found.index else None
        add(m, "S8", "TPE+shrink found rate on defect targets: points below the baseline family", drop, ">=",
            spec["S8"]["min_drop_points"])
    limit = spec["S7"]["max_gap_fraction"]
    for method, prefix in GAP_METHODS.items():
        path = ROOT / "results" / "analysis" / f"gap_{prefix}.csv"
        if args.name or not path.exists():
            continue
        for _, g in pd.read_csv(path).iterrows():
            out.append({"model": f"method: {method}", "family": prefix, "id": "S7", "level": "should",
                        "check": f"relative generalization gap, {g['type']}", "value": round(float(g["relative_gap"]), 4),
                        "limit": f"<= {limit}", "result": "PASS" if g["relative_gap"] <= limit else "FAIL"})

    t = pd.DataFrame(out)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / f"spec_table{suffix}.csv", index=False)
    shall = t[t["level"] == "shall"]
    summary = shall.groupby("model")["result"].agg(
        passed=lambda r: int((r == "PASS").sum()), failed=lambda r: int((r == "FAIL").sum()),
        not_available=lambda r: int((r == "N/A").sum())).reset_index()
    summary["accepted"] = (summary["failed"] == 0) & (summary["not_available"] == 0)
    summary.to_csv(OUT / f"spec_summary{suffix}.csv", index=False)
    print(summary.to_string(index=False))
    fails = shall[shall["result"] == "FAIL"].groupby(["family", "id"]).size().unstack(fill_value=0)
    print(fails.to_string())


if __name__ == "__main__":
    main()
