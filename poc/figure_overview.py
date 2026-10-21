"""One-page overview figure: what the perturbations look like, and the leave-one-out result.

Top: one test wafer and the four perturbation types at the levels used in the table.
Bottom: change in macro-F1 against the baseline CNN (mean over 3 model seeds) for each
augmentation variant; boxed cells are the perturbation that variant never saw in training.
Reads results/robustness_v4/r1_loo_matrix.csv. Output: results/figures/overview.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts run with python -I

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle

import wafer
from eda import CMAP
from wafer import ROOT

OUT = ROOT / "results" / "figures"
INK, INK_2 = "#0b0b0b", "#52514e"
DIVERGING = LinearSegmentedColormap.from_list("red_gray_blue", ["#e34948", "#f0efec", "#2a78d6"])

COLUMNS = [  # (column in the matrix, label)
    ("p_add@0.1", "added noise\n10%"),
    ("p_drop@0.3", "failing dies read\nas passing 30%"),
    ("coarsen@2", "lower resolution\n2x"),
    ("occl_remove@0.2", "sector cut out\n20%"),
    ("occl_pass@0.2", "sector read as\npassing 20%"),
    ("clean", "no\nperturbation"),
]
ROWS = [  # (family, label, held-out columns)
    ("cnn_aug_all", "all four types", []),
    ("cnn_aug_no_noise", "all but noise", ["p_add@0.1"]),
    ("cnn_aug_no_drop", "all but read-as-passing", ["p_drop@0.3"]),
    ("cnn_aug_no_coarsen", "all but lower resolution", ["coarsen@2"]),
    ("cnn_aug_no_occl", "all but sector loss", ["occl_remove@0.2", "occl_pass@0.2"]),
]
EXAMPLES = [
    ("original", {}),
    ("added noise 10%", {"p_add": 0.1}),
    ("read as passing 30%", {"p_drop": 0.3}),
    ("lower resolution 2x", {"coarsen": 2}),
    ("sector cut out 20%", {"occl_center": 300, "occl_width": 0.2}),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    loo = pd.read_csv(ROOT / "results" / "robustness_v4" / "r1_loo_matrix.csv").set_index("family")
    maps, meta = wafer.load_processed()
    pick = meta.index[(meta["label"] == "Center") & (meta["h"] >= 30) & (meta["die_size"] > 100)][7]
    m = maps[pick]

    fig = plt.figure(figsize=(11, 7.2), facecolor="white")
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.55], hspace=0.28)
    top = gs[0].subgridspec(1, len(EXAMPLES), wspace=0.08)
    for j, (title, params) in enumerate(EXAMPLES):
        ax = fig.add_subplot(top[j])
        ax.imshow(wafer.apply(m, params, seed=0), cmap=CMAP, vmin=0, vmax=2, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, fontsize=10, color=INK)
    fig.text(0.125, 0.955, "A. One test wafer (class Center) and the four perturbation types; red = failing die",
             fontsize=11, color=INK, weight="bold")

    ax = fig.add_subplot(gs[1])
    vals = np.array([[loo.loc[f, c] for c, _ in COLUMNS] for f, _, _ in ROWS])
    lim = max(0.17, np.abs(vals).max())
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-lim, vmax=lim)
    ax.imshow(vals, cmap=DIVERGING, norm=norm, aspect="auto")
    for i, (f, _, held) in enumerate(ROWS):
        for j, (c, _) in enumerate(COLUMNS):
            v = vals[i, j]
            ax.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=10,
                    color="white" if abs(v) > 0.11 else INK)
            if c in held:
                ax.add_patch(Rectangle((j - 0.48, i - 0.46), 0.96, 0.92, fill=False, lw=2.2, ec=INK))
    ax.set_xticks(range(len(COLUMNS)), [lbl for _, lbl in COLUMNS], fontsize=9, color=INK)
    ax.set_yticks(range(len(ROWS)), [lbl for _, lbl, _ in ROWS], fontsize=9.5, color=INK)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_ylabel("perturbations used\nin training", fontsize=9.5, color=INK_2)
    ax.set_xlabel("perturbation at test time", fontsize=9.5, color=INK_2)
    ax.set_title("B. Change in macro-F1 after retraining with augmentation, vs. the baseline CNN "
                 "(mean of 3 model seeds; test lots)\nBoxed: the type left out of training - "
                 "the gain disappears exactly there", fontsize=10.5, color=INK, loc="left")
    fig.savefig(OUT / "overview.png", dpi=180, bbox_inches="tight", facecolor="white")
    print(f"saved {OUT / 'overview.png'}")


if __name__ == "__main__":
    main()
