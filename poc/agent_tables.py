"""The agent as the system under test: result table, failure-mode table and cost breakdown,
all from the files of an existing search run (nothing is re-run).

  python agent_tables.py --tag r5
Outputs (results/analysis/):
  agent_table.csv     one row per search method: share of targets with a valid failure, share with
                      a failure of magnitude <= 1 within 10 / 20 / 40 queries, median magnitude of the
                      smallest failure, wafers with an escape, and queries / seconds / tokens per
                      valid failure (means over the search repeats)
  agent_failures.csv  one row per agent version: decisions, share of invalid queries, repeated
                      proposals, stalls, tool misuse / tool calls, format errors (agent_logs.py),
                      plus two counts the step logs miss: queries identical to an earlier query on
                      the same wafer (by where they came from) and shrink calls that start from a
                      setting already shrunk before
  agent_cost.csv      tokens and seconds by agent version and step type (propose / shrink), and how
                      the wall-clock time splits into language-model time and everything else
  agent_cost.png

The time columns depend on the machine the run was made on (see the run's run_config.json).
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts run with python -I

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import agent_logs
from wafer import BOUNDS, ROOT

SEARCH = ROOT / "results" / "search"
OUT = ROOT / "results" / "analysis"
KNOBS = ["coarsen", "p_add", "p_drop", "occl_center", "occl_width"]
LIMITS = {"coarsen": (1, BOUNDS["coarsen"]), "p_add": (0.0, BOUNDS["p_add"]), "p_drop": (0.0, BOUNDS["p_drop"]),
          "occl_center": (0.0, 360.0), "occl_width": (0.0, BOUNDS["occl_width"])}
RUN = ["method", "seed", "wafer_id"]


def result_table(summary, cost):
    cols = ["found_rate_defect", "le1_q10", "le1_q20", "le1_q40", "median_min_mag", "wafers_with_escape"]
    t = summary.groupby("method")[cols].mean()
    t.insert(0, "repeats", summary.groupby("method")["seed"].nunique())
    t.insert(1, "targets", summary.groupby("method")["targets_defect"].first())
    c = cost.set_index("method")[["queries_per_failure", "seconds_per_failure", "tokens_per_failure"]]
    return t.join(c).reset_index()


def repeated_queries(rec):
    """Queries whose settings equal (to 3 decimals, the precision the agent keeps track of) an
    earlier query of the same search on the same wafer, by where the query came from."""
    key = rec[KNOBS].round(3).astype(str).agg("|".join, axis=1)
    again = key.groupby([rec[c] for c in RUN]).transform(lambda s: s.duplicated()).to_numpy(dtype=bool)
    t = rec.assign(again=again).groupby("method").agg(queries=("again", "size"), identical=("again", "sum"))
    by_source = rec[again].groupby(["method", "source"]).size().unstack(fill_value=0)
    return t.join(by_source.add_prefix("identical_from_"), how="left").fillna(0).astype(int)


def _base_key(reply):
    """The starting setting of a shrink call, clipped to the knob ranges as the search does."""
    m = re.search(r"\{.*\}", reply, re.S)
    try:
        base = json.loads(m.group(0)).get("base") if m else None
    except json.JSONDecodeError:
        return None
    if not isinstance(base, list) or len(base) != len(KNOBS):
        return None
    out = []
    for k, v in zip(KNOBS, base):
        lo, hi = LIMITS[k]
        try:
            v = min(max(float(v), lo), hi)
        except (TypeError, ValueError):
            v = lo
        out.append(round(int(round(v)) if k == "coarsen" else v, 4))
    return tuple(out)


def repeated_shrink_calls(transcripts):
    """Shrink calls whose starting setting equals that of an earlier shrink call on the same wafer."""
    t = transcripts[transcripts["action"] == "shrink"].copy()
    if t.empty:
        return pd.DataFrame(columns=["shrink_calls", "shrink_calls_same_start"])
    t["base"] = t["reply"].map(_base_key)
    t = t.sort_values(RUN + ["step"])
    t["again"] = t.groupby(RUN)["base"].transform(lambda s: s.duplicated()).to_numpy(dtype=bool) & t["base"].notna().to_numpy()
    return t.groupby("method").agg(shrink_calls=("again", "size"), shrink_calls_same_start=("again", "sum"))


def cost_breakdown(steps, calls, cost):
    """Rows per agent version and step type (from the step logs), plus one row per version for the
    whole search, where the wall-clock time is split into language-model time and the rest."""
    by_step = steps.groupby(["method", "action"]).agg(steps=("step", "size"), queries=("queries", "sum"),
                                                      tokens_in=("tokens_in", "sum"), tokens_out=("tokens_out", "sum"),
                                                      seconds=("seconds", "sum")).reset_index()
    total = calls.groupby("method").agg(steps=("llm_calls", "sum"), tokens_in=("tokens_in", "sum"),
                                        tokens_out=("tokens_out", "sum"), seconds=("seconds", "sum"),
                                        llm_seconds=("llm_seconds", "sum"))
    total = total[total["steps"] > 0].reset_index()
    total["action"] = "all steps and queries"
    total["queries"] = total["method"].map(cost.set_index("method")["queries"])
    out = pd.concat([by_step, total], ignore_index=True)
    out["valid_failures"] = out["method"].map(cost.set_index("method")["valid_failures"])
    for c in ("tokens_in", "tokens_out", "seconds", "llm_seconds"):
        out[f"{c}_per_failure"] = out[c] / out["valid_failures"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="r5")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(SEARCH / f"summary_seed0_{args.tag}.csv")
    cost = pd.read_csv(SEARCH / f"cost_seed0_{args.tag}.csv")
    calls = pd.read_csv(SEARCH / f"calls_seed0_{args.tag}.csv")
    rec = pd.read_csv(SEARCH / f"records_seed0_{args.tag}.csv")

    table = result_table(summary, cost)
    table.to_csv(OUT / "agent_table.csv", index=False)
    print(table.round(3).to_string(index=False))

    con = agent_logs.connect(args.tag)
    modes = con.sql(agent_logs.FAILURE_MODES).df().set_index("method")
    steps = con.sql("SELECT * FROM steps").df()
    files = sorted(SEARCH.glob(f"agent_transcripts_seed0_{args.tag}_*.jsonl"))
    transcripts = pd.concat([pd.read_json(f, lines=True) for f in files], ignore_index=True)
    failures = modes.join(repeated_queries(rec).drop(columns="queries"), how="left").join(
        repeated_shrink_calls(transcripts).drop(columns="shrink_calls"), how="left")
    failures.reset_index().to_csv(OUT / "agent_failures.csv", index=False)
    print(failures.to_string())
    print("identical queries, every method:")
    print(repeated_queries(rec).to_string())

    breakdown = cost_breakdown(steps, calls, cost)
    breakdown.to_csv(OUT / "agent_cost.csv", index=False)
    print(breakdown.round(2).to_string(index=False))

    whole = breakdown[breakdown["action"] == "all steps and queries"].set_index("method")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    x = np.arange(len(whole))
    axes[0].bar(x, whole["tokens_in_per_failure"], label="prompt tokens", color="#1f77b4")
    axes[0].bar(x, whole["tokens_out_per_failure"], bottom=whole["tokens_in_per_failure"], label="reply tokens", color="#ff7f0e")
    axes[0].set_ylabel("tokens per valid failure")
    other = whole["seconds_per_failure"] - whole["llm_seconds_per_failure"]
    axes[1].bar(x, whole["llm_seconds_per_failure"], label="language model", color="#1f77b4")
    axes[1].bar(x, other, bottom=whole["llm_seconds_per_failure"], label="classifier queries and the rest", color="#7f7f7f")
    axes[1].set_ylabel("seconds per valid failure")
    for ax in axes:
        ax.set_xticks(x, whole.index, fontsize=8)
        ax.grid(alpha=0.3, axis="y")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "agent_cost.png", dpi=130)
    print(f"saved to {OUT}")


if __name__ == "__main__":
    main()
