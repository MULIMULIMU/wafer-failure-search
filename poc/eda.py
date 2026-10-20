"""Dataset overview and a perturbation gallery (to eyeball whether perturbed maps keep their label).
Outputs: results/eda/summary.md, examples.png, perturbation_gallery.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts run with python -I

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

import wafer
from wafer import CLASSES, ROOT

OUT = ROOT / "results" / "eda"
CMAP = ListedColormap(["white", "#9ec5e8", "#c0392b"])  # outside, pass, fail
GALLERY = [
    ("original", {}),
    ("rotate 90", {"angle": 90}),
    ("coarsen 2", {"coarsen": 2}),
    ("coarsen 3 (max)", {"coarsen": 3}),
    ("p_add 0.05 (max)", {"p_add": 0.05}),
    ("p_drop 0.3 (max)", {"p_drop": 0.3}),
    ("cut-out 0.2 (max)", {"occl_center": 45, "occl_width": 0.2}),
    ("escape 0.2 (max)", {"occl_center": 45, "occl_width": 0.2, "occl_mode": "pass"}),
]


def show(ax, m, title=""):
    ax.imshow(m, cmap=CMAP, vmin=0, vmax=2, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=8)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    maps, meta = wafer.load_processed()
    ok = (meta["die_size"] > 100) & (meta["h"] >= 10) & (meta["w"] >= 10)
    lots_per_class = meta.groupby("label")["lot"].nunique()
    lines = [
        "# WM-811K labeled subset",
        f"- labeled wafers: {len(meta):,} (after die-size filter: {ok.sum():,})",
        f"- lots: {meta['lot'].nunique():,}; wafers per lot: median {meta.groupby('lot').size().median():.0f}",
        f"- map size: median {meta['h'].median():.0f} x {meta['w'].median():.0f}, "
        f"range {meta['h'].min()}-{meta['h'].max()} rows",
        "",
        "| class | wafers | lots | median yield | original split Training/Test |",
        "|---|---|---|---|---|",
    ]
    for c in CLASSES:
        d = meta[meta["label"] == c]
        tt = d["split_orig"].value_counts()
        lines.append(f"| {c} | {len(d):,} | {lots_per_class.get(c, 0):,} | {d['yield'].median():.3f} | "
                     f"{tt.get('Training', 0):,} / {tt.get('Test', 0):,} |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(3, len(CLASSES), figsize=(1.6 * len(CLASSES), 5))
    for j, c in enumerate(CLASSES):
        pool = np.flatnonzero((meta["label"] == c) & ok)
        for i, k in enumerate(rng.choice(pool, size=3, replace=False)):
            show(axes[i, j], maps[k], c if i == 0 else "")
    fig.tight_layout()
    fig.savefig(OUT / "examples.png", dpi=130)

    fig, axes = plt.subplots(len(CLASSES) - 1, len(GALLERY), figsize=(1.7 * len(GALLERY), 1.8 * (len(CLASSES) - 1)))
    for i, c in enumerate(CLASSES[:-1]):
        pool = np.flatnonzero((meta["label"] == c) & ok & (meta["h"] >= 30))
        m = maps[rng.choice(pool)]
        for j, (name, params) in enumerate(GALLERY):
            pert = wafer.apply(m, params, seed=0)
            v = wafer.validity(m, pert, params.get("angle", 0.0))
            note = f"kept {v['retention']:.0%}, +{max(v['growth'], 0):.0%}" + ("" if v["valid"] else " INVALID")
            show(axes[i, j], pert, f"{name}\n{note}" if i == 0 else note)
        axes[i, 0].set_ylabel(c, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "perturbation_gallery.png", dpi=130)
    print(f"saved to {OUT}")


if __name__ == "__main__":
    main()
