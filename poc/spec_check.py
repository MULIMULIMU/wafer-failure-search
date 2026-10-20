"""Judge each model against the test specification (S1-S5); S6 is the regression suite in CI.

  python spec_check.py --spec regression/test_spec.json --r1 r1 --models cnn,cnn_aug_all,...

Inputs: test macro-F1 from training records (results/baselines, results/training), robustness rows
from robustness_v4.py, gate curves from abstain.py. Output: results/spec/<spec name>_table.csv,
one row per model and criterion with value, limit and PASS / FAIL.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts run with python -I

import pandas as pd

from wafer import ROOT

OUT = ROOT / "results" / "spec"


def clean_f1(model):
    if model == "cnn":
        return json.loads((ROOT / "results" / "baselines" / "metrics_seed0.json").read_text())["cnn"]["macro_f1"]
    path = ROOT / "results" / "training" / f"{model}.json"
    if not path.exists():
        path = ROOT / "results" / "feasibility" / f"train_{model.replace('cnn_aug_', '')}_seed0.json"
    return json.loads(path.read_text())["macro_f1"]


def check(spec, model, r1, gates):
    rows = []
    rob = r1[r1["model"] == model].set_index(["knob", "level"])

    def add(sid, what, value, op, limit):
        ok = value >= limit if op == ">=" else value <= limit
        rows.append({"model": model, "id": sid, "criterion": what, "value": round(float(value), 4),
                     "limit": f"{op} {limit}", "result": "PASS" if ok else "FAIL"})

    s = spec["S1"]
    add("S1", "clean test macro-F1", clean_f1(model), ">=", round(clean_f1("cnn") - s["max_drop"], 4))
    s = spec["S2"]
    add("S2", f"macro-F1 at {s['knob']} {s['level']}", rob.loc[(s["knob"], s["level"]), "macro_f1"], ">=", s["min"])
    s = spec["S3"]
    g = gates[(gates["model"] == model) & (gates["val_coverage"] == s["coverage"])].set_index(["knob", "level"])
    for knob, level in s["conditions"]:
        if (knob, level) in g.index:
            add("S3", f"escape rate (automatic part, {s['coverage']}% coverage) at {knob} {level}",
                g.loc[(knob, level), "escape_auto"], "<=", s["max"])
    s = spec["S4"]
    add("S4", f"F1 {s['class']} at {s['knob']} {s['level']}", rob.loc[(s["knob"], s["level"]), f"f1_{s['class']}"],
        ">=", s["min"])
    s = spec["S5"]
    for knob, level in s["conditions"]:
        add("S5", f"overkill rate at {knob} {level}", rob.loc[(knob, level), "overkill_rate"], "<=", s["max"])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default=str(ROOT / "regression" / "test_spec.json"))
    ap.add_argument("--r1", default="r1")
    ap.add_argument("--models", required=True)
    args = ap.parse_args()
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    r1 = pd.read_csv(ROOT / "results" / "robustness_v4" / f"{args.r1}_rows.csv")
    gates = pd.read_csv(ROOT / "results" / "abstain" / "curves.csv")
    rows = []
    for model in args.models.split(","):
        rows.extend(check(spec, model, r1, gates))
    t = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    name = Path(args.spec).stem
    t.to_csv(OUT / f"{name}_table.csv", index=False)
    print(t.to_string(index=False))
    print(t.groupby("model")["result"].apply(lambda r: f"{(r == 'PASS').sum()}/{len(r)} pass").to_string())


if __name__ == "__main__":
    main()
