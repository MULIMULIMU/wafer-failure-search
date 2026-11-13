"""Show the smallest failure found per wafer next to the original map, to check by eye that
the perturbed map still deserves its original label.
Usage: python show_failures.py <tag> [<tag> ...]  -> results/search/failures_<tags>.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts run with python -I

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import wafer
from eda import show
from wafer import CLASSES, ROOT

OUT = ROOT / "results" / "search"
KNOBS = ["coarsen", "p_add", "p_drop", "occl_center", "occl_width"]


def main():
    tags = sys.argv[1:]
    rec = pd.concat([pd.read_csv(OUT / f"records_seed0_{t}.csv") for t in tags], ignore_index=True)
    rec = rec[rec["failure"] & (rec["model"] == "cnn")]
    best = rec.loc[rec.groupby("wafer_id")["magnitude"].idxmin()].sort_values("true")
    maps, _ = wafer.load_processed()
    n = len(best)
    cols = 4
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, 2 * cols, figsize=(2.0 * 2 * cols, 2.3 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for k, (_, r) in enumerate(best.iterrows()):
        i, j = divmod(k, cols)
        m = maps[int(r["wafer_id"])]
        params = {key: r[key] for key in KNOBS}
        params["occl_mode"] = r.get("occl_mode", "remove") if isinstance(r.get("occl_mode"), str) else "remove"
        pert = wafer.apply(m, params, seed=0)
        knobs = ", ".join(f"{key} {r[key]:.2g}" for key in ["p_add", "p_drop", "occl_width"] if r[key] > 0)
        if r["coarsen"] > 1:
            knobs = f"coarsen {int(r['coarsen'])}" + (", " + knobs if knobs else "")
        show(axes[i, 2 * j], m, f"{CLASSES[int(r['true'])]} (true)")
        show(axes[i, 2 * j + 1], pert, f"-> {CLASSES[int(r['pred'])]} [{r['method']}]\nmag {r['magnitude']:.2f}: {knobs}")
        axes[i, 2 * j].axis("on")
        axes[i, 2 * j + 1].axis("on")
    fig.tight_layout()
    name = "failures_" + "_".join(tags) + ".png"
    fig.savefig(OUT / name, dpi=120)
    print(f"saved {OUT / name}")


if __name__ == "__main__":
    main()
