"""Anytime curves: mean smallest failing magnitude found within the first q queries (4 = none found).
Usage: python plot_search.py <tag> [<tag> ...]  (record files results/search/records_seed0_<tag>.csv)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts run with python -I

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from wafer import ROOT

OUT = ROOT / "results" / "search"


def anytime(rec):
    """(method, model) -> array of mean best magnitude after 1..budget queries."""
    curves = {}
    for (model, method), g in rec.groupby(["model", "method"]):
        runs = []
        for _, d in g.groupby(["seed", "wafer_id"]):
            d = d.sort_values("query")
            mag = np.minimum.accumulate(np.where(d["failure"], d["magnitude"], 4.0))
            runs.append(mag)
        n = max(len(r) for r in runs)  # a run that stopped early keeps its last value
        runs = [np.concatenate([r, np.full(n - len(r), r[-1])]) for r in runs]
        curves[(model, method)] = np.mean(runs, axis=0)
    return curves


def main():
    tags = sys.argv[1:]
    rec = pd.concat([pd.read_csv(OUT / f"records_seed0_{t}.csv") for t in tags])
    curves = anytime(rec)
    models = sorted({m for m, _ in curves})
    fig, axes = plt.subplots(1, len(models), figsize=(5.5 * len(models), 4), squeeze=False)
    styles = {  # method: (colour, line style); agents in warm colours, shrink variants dashed
        "grid": ("#7f7f7f", "-"), "random": ("#1f77b4", "-"),
        "tpe": ("#2ca02c", "-"), "tpe_shrink": ("#2ca02c", "--"),
        "agent": ("#d62728", "-"), "agent_v2": ("#d62728", "-"), "agent_v3": ("#d62728", "--"),
    }
    for ax, model in zip(axes[0], models):
        for (m, method), c in sorted(curves.items()):
            if m == model:
                color, ls = styles.get(method, (None, "-"))
                ax.plot(np.arange(1, len(c) + 1), c, ls, label=method, color=color, lw=2)
        ax.set_title(f"{model}: smallest failing perturbation found")
        ax.set_xlabel("classifier queries used")
        ax.set_ylabel("mean magnitude (4 = none found)")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    name = "anytime_" + "_".join(tags) + ".png"
    fig.savefig(OUT / name, dpi=130)
    print(f"saved {OUT / name}")


if __name__ == "__main__":
    main()
