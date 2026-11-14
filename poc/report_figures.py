"""Figures for the report, drawn from result files that already exist (nothing is re-run).

  python report_figures.py     -> results/figures/
    transfer_matrix.png   gain in macro-F1 over the baseline CNN (mean of 3 model seeds): left, models
                          trained on all perturbation types but one; right, models trained on a single
                          type. Outlined cells: the type the model did not see (left) / did see (right)
    gap.png               in-type against held-out gain per perturbation type, for plain augmentation,
                          AugMix and (sector loss only) masked-reconstruction pretraining
    roc.png               defect against defect-free: escape rate against false-alarm rate for the
                          baseline and the all-augmentation model under the three stress conditions.
                          The marked points are the 5% false-alarm operating points of the
                          specification, read from results/analysis/roc.csv (mean of the model seeds)
    anytime_r5.png        share of targets with a valid failure against queries used, per search method
    repeatability.png     how often the regression fixtures fail again under new noise draws
    two_networks.png      the small CNN and the ResNet-18 side by side: defect targets with a valid
                          failure before and after retraining (the same targets); frozen failures of the
                          small baseline that pass (for the small baseline itself, the two seeds the
                          failures were not found on); gain in macro-F1 with a perturbation type in
                          training against left out
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts run with python -I

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import PercentFormatter
from scipy.special import softmax
from sklearn.metrics import roc_curve

import wafer
from wafer import ROOT

RES = ROOT / "results"
OUT = RES / "figures"
NONE = wafer.CLASS_TO_ID["none"]
INK = "#0b0b0b"
DIVERGING = LinearSegmentedColormap.from_list("red_gray_blue", ["#e34948", "#f0efec", "#2a78d6"])
BASE, REPAIRED = "#c0392b", "#1f77b4"
TYPES = ["noise", "drop", "coarsen", "occl"]
TYPE_LABELS = {"noise": "added noise", "drop": "read as passing", "coarsen": "lower resolution", "occl": "sector loss"}


def _heat(ax, vals, rows, cols, boxed, lim):
    ax.imshow(vals, cmap=DIVERGING, norm=TwoSlopeNorm(vcenter=0.0, vmin=-lim, vmax=lim), aspect="auto")
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            ax.text(j, i, f"{vals[i, j]:+.3f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(vals[i, j]) > 0.65 * lim else INK)
            if (i, j) in boxed:
                ax.add_patch(Rectangle((j - 0.48, i - 0.46), 0.96, 0.92, fill=False, lw=2.0, ec=INK))
    ax.set_xticks(range(len(cols)), cols, fontsize=8)
    ax.set_yticks(range(len(rows)), rows, fontsize=8.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def transfer_matrix():
    loo = pd.read_csv(RES / "robustness_v4" / "r1_loo_matrix.csv").set_index("family")
    cols = ["p_add@0.1", "p_drop@0.3", "coarsen@2", "occl_remove@0.2", "occl_pass@0.2"]
    col_labels = ["added noise\n10%", "read as\npassing 30%", "lower\nresolution 2x", "sector cut\nout 20%", "sector read as\npassing 20%"]
    fams = [("cnn_aug_all", "all four types", []), ("cnn_aug_no_noise", "all but noise", [0]),
            ("cnn_aug_no_drop", "all but read-as-passing", [1]), ("cnn_aug_no_coarsen", "all but lower resolution", [2]),
            ("cnn_aug_no_occl", "all but sector loss", [3, 4])]
    left = np.array([[loo.loc[f, c] for c in cols] for f, _, _ in fams])
    single = pd.read_csv(RES / "analysis" / "transfer_cnn_aug.csv").set_index("trained_on")
    right = single.loc[TYPES, TYPES].to_numpy()
    lim = max(0.17, np.abs(left).max(), np.abs(right).max())
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.9), gridspec_kw={"width_ratios": [5, 4]})
    _heat(axes[0], left, [lbl for _, lbl, _ in fams], col_labels, {(i, j) for i, (_, _, held) in enumerate(fams) for j in held}, lim)
    axes[0].set_title("trained on all types but one (outlined: the type left out)", fontsize=9.5, loc="left")
    axes[0].set_ylabel("perturbations in training", fontsize=9)
    _heat(axes[1], right, [f"only {TYPE_LABELS[t]}" for t in TYPES], [TYPE_LABELS[t].replace(" ", "\n", 1) for t in TYPES],
          {(i, i) for i in range(len(TYPES))}, lim)
    axes[1].set_title("trained on one type (outlined: the type trained on)", fontsize=9.5, loc="left")
    for ax in axes:
        ax.set_xlabel("perturbation at test time", fontsize=9)
    fig.suptitle("Change in macro-F1 against the baseline CNN (mean of 3 model seeds, test lots)", fontsize=10.5, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "transfer_matrix.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def gap():
    plain = pd.read_csv(RES / "analysis" / "gap_cnn_aug.csv").set_index("type")
    augmix = pd.read_csv(RES / "analysis" / "gap_cnn_augmix.csv").set_index("type")
    b3_path = RES / "analysis" / "gap_cnn_b3_aug.csv"
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    x = np.arange(len(TYPES))
    w = 0.2
    series = [("plain augmentation, type in training", plain["in_type_gain"], "#1f77b4", None),
              ("plain augmentation, type held out", plain["held_out_gain"], "#1f77b4", "//"),
              ("AugMix, type in training", augmix["in_type_gain"], "#ff7f0e", None),
              ("AugMix, type held out", augmix["held_out_gain"], "#ff7f0e", "//")]
    for k, (label, s, color, hatch) in enumerate(series):
        ax.bar(x + (k - 1.5) * w, s.reindex(TYPES), w, label=label, color=color if hatch is None else "white",
               edgecolor=color, hatch=hatch)
    if b3_path.exists():
        b3 = pd.read_csv(b3_path).set_index("type").loc["occl"]
        j = TYPES.index("occl")
        ax.plot([j - 1.5 * w, j - 0.5 * w], [b3["in_type_gain"], b3["held_out_gain"]], "k^", ms=7,
                label="with masked-reconstruction pretraining (sector loss only)")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x, [TYPE_LABELS[t] for t in TYPES])
    ax.set_ylabel("gain in macro-F1 over the baseline CNN")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUT / "gap.png", dpi=160)
    plt.close(fig)


def roc():
    z = np.load(RES / "analysis" / "cache_test.npz")
    y = z["y"]
    defect = y != NONE
    table = pd.read_csv(RES / "analysis" / "roc.csv")  # operating_points.py roc: what spec item S3a reads
    conds = [("coarsen", "2", "lower resolution 2x"), ("p_drop", "0.2", "20% of failing dies read as passing"),
             ("occl_remove", "0.2", "20% sector cut out")]
    fams = [("baseline CNN", ["cnn", "cnn_m1", "cnn_m2"], BASE), ("all-types augmentation", ["cnn_aug_all", "cnn_aug_all_m1", "cnn_aug_all_m2"], REPAIRED)]
    fig, axes = plt.subplots(1, len(conds), figsize=(4.3 * len(conds), 3.9), sharey=True)
    for ax, (knob, level, title) in zip(axes, conds):
        for (label, models, color), offset in zip(fams, ((9, 12), (11, -11))):  # labels above / below the points
            for k, m in enumerate(models):
                score = 1 - softmax(z[f"{m}|{knob}|{level}|logits"], 1)[:, NONE]
                fa, tpr, _ = roc_curve(defect, score)
                ax.plot(fa, 1 - tpr, color=color, lw=1.3, alpha=0.8, label=label if k == 0 else None)
            point = table[table["model"].isin(models) & (table["knob"] == knob) & (table["level"] == float(level))]
            at = (point["false_alarm"].mean(), point["escape_at_fa"].mean())
            ax.plot(*at, "o", color=color, ms=6)
            ax.annotate(f"{at[1]:.0%}", at, textcoords="offset points", xytext=offset, fontsize=9, color=color,
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1})
        ax.axvline(0.05, color=INK, lw=0.8, ls=":")
        ax.set_xlim(0, 0.3)
        ax.set_ylim(0, 0.6)
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("false-alarm rate (defect-free called defective)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("escape rate (defect called defect-free)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "roc.png", dpi=160)
    plt.close(fig)


def anytime_r5():
    rec = pd.read_csv(RES / "search" / "records_seed0_r5.csv")
    budget = int(rec["query"].max()) + 1
    styles = {"random": ("#7f7f7f", "-"), "tpe_shrink": ("#2ca02c", "-"), "agent_v3": ("#d62728", "--"),
              "agent_v3p": ("#d62728", "-"), "agent_hybrid": ("#9467bd", "-")}
    names = {"random": "random", "tpe_shrink": "TPE + shrink", "agent_v3": "agent v3", "agent_v3p": "agent v3p", "agent_hybrid": "agent + TPE"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, limit, title in zip(axes, (np.inf, 1.0), ("any valid failure", "a valid failure of magnitude 1 or less")):
        for method, g in rec.groupby("method"):
            runs = g.groupby(["seed", "wafer_id"])
            f = g[g["failure"] & (g["magnitude"] <= limit)]
            first = f.groupby(["seed", "wafer_id"])["query"].min().reindex(runs.size().index)
            curve = [(first < q).mean() for q in range(1, budget + 1)]
            color, ls = styles.get(method, (None, "-"))
            ax.plot(range(1, budget + 1), curve, ls, color=color, lw=1.8, label=names.get(method, method))
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("classifier queries used")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("share of the 32 targets")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "anytime_r5.png", dpi=160)
    plt.close(fig)


def repeatability():
    path = RES / "analysis" / "repeatability_fixtures.csv"
    if not path.exists():
        return
    f = pd.read_csv(path)
    noisy, det = f[f["noise_knob"]], f[~f["noise_knob"]]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    bins = np.linspace(0, 1, 11)
    ax.hist(noisy["reproduced"], bins=bins, color="#ff7f0e", edgecolor="white",
            label=f"with a noise knob ({len(noisy)} fixtures)")
    ax.bar(1.06, len(det), width=0.08, color="#1f77b4", label=f"no noise knob ({len(det)} fixtures): always 100%")
    ax.set_xticks(list(bins[::2]) + [1.06], [f"{b:.0%}" for b in bins[::2]] + ["fixed"])
    ax.set_xlabel("share of 20 new noise draws on which the fixture is again a valid failure of the baseline")
    ax.set_ylabel("fixtures")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUT / "repeatability.png", dpi=160)
    plt.close(fig)


def two_networks():
    search_path = RES / "analysis" / "search_resnet18.csv"
    if not search_path.exists():
        return
    nets = [("small CNN", "0.58 M parameters", "cnn", "r3_remove"), ("ResNet-18", "11.2 M parameters", "resnet18", "r3_resnet18")]
    recipes = [("", BASE), ("_aug_all", REPAIRED)]
    x, w = np.arange(len(nets)), 0.36
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1, 1, 1.35]})

    ax = axes[0]  # the search, on the targets the small baseline is confident about
    s = pd.read_csv(search_path)
    s = s[s["method"] == "tpe_shrink"].set_index(["tag", "family"])
    for k, (suffix, color) in enumerate(recipes):
        for xi, (_, _, base, tag) in zip(x, nets):
            row = s.loc[(tag, base + suffix)]
            at, mean, std = xi + (k - 0.5) * w, row["found_rate_defect_mean"], row["found_rate_defect_std"]
            ax.bar(at, mean, w * 0.94, yerr=std, color=color, error_kw={"lw": 1, "capsize": 2.5, "ecolor": INK})
            ax.text(at, mean + std + 0.015, f"{mean:.0%}", ha="center", fontsize=9, color=INK)
    ax.set_ylim(0, 0.85)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title("defect wafers with a valid failure found\n(the same 64 target wafers, 40 queries each)", fontsize=9.5, loc="left")

    ax = axes[1]  # the regression suite; the small baseline's first seed is the model the failures were found on
    models = {"cnn": ["cnn_m1", "cnn_m2"]}
    for k, (suffix, color) in enumerate(recipes):
        for xi, (_, _, base, _) in zip(x, nets):
            fam = base + suffix
            passed = [json.loads((RES / "regression" / f"{m}.json").read_text())["passed"]
                      for m in models.get(fam, [fam, fam + "_m1", fam + "_m2"])]
            at = xi + (k - 0.5) * w
            ax.bar(at, np.mean(passed), w * 0.94, color=color)
            ax.plot(np.linspace(at - 0.07, at + 0.07, len(passed)), passed, "o", ms=4.5, mfc="white", mec=INK, mew=0.9)
            ax.text(at, max(passed) + 3.5, f"{np.mean(passed):.0f}", ha="center", fontsize=9, color=INK)
    ax.axhline(119, color=INK, lw=0.8, ls=":")
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 30, 60, 90, 119])
    ax.set_title("frozen failures of the small baseline that pass\n(of 119; dots: model seeds)", fontsize=9.5, loc="left")

    for ax in axes[:2]:
        ax.set_xticks(x, [f"{name}\n{size}" for name, size, _, _ in nets], fontsize=9)

    ax = axes[2]  # leave-one-out: the two types with a large gain
    types = [("coarsen", "lower resolution"), ("occl", "sector loss")]
    centers = []
    for i, (t, _) in enumerate(types):
        for j, (_, _, base, _) in enumerate(nets):
            g = pd.read_csv(RES / "analysis" / f"gap_{base}_aug.csv").set_index("type").loc[t]
            centers.append(i * 2.5 + j)
            for at, v, style in [(centers[-1] - 0.2, g["in_type_gain"], {"color": REPAIRED}),
                                 (centers[-1] + 0.2, g["held_out_gain"], {"color": "white", "edgecolor": REPAIRED, "hatch": "//"})]:
                ax.bar(at, v, w * 0.94, **style)
                ax.text(at, max(v, 0) + 0.004, f"{v:+.3f}", ha="center", fontsize=8.5, color=INK)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_ylim(-0.02, 0.2)
    ax.set_yticks(np.arange(0, 0.21, 0.05))
    ax.set_xticks(centers, [name for name, _, _, _ in nets] * len(types), fontsize=9)
    ax.set_xticks([i * 2.5 + 0.5 for i in range(len(types))], [f"\n{label}" for _, label in types], minor=True, fontsize=9)
    ax.set_title("gain in macro-F1 over the network's own baseline\n(perturbation at test time; mean of 3 model seeds)", fontsize=9.5, loc="left")

    for ax in axes:
        ax.grid(alpha=0.3, axis="y")
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", which="both", length=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.legend(handles=[Patch(color=BASE, label="baseline"), Patch(color=REPAIRED, label="retrained with all four perturbation types"),
                        Patch(facecolor="white", edgecolor=REPAIRED, hatch="//", label="retrained with all types but the one tested")],
               loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "two_networks.png", dpi=160, facecolor="white")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for draw in (transfer_matrix, gap, roc, anytime_r5, repeatability, two_networks):
        draw()
        print(f"{draw.__name__} done")
    print(f"saved to {OUT}")


if __name__ == "__main__":
    main()
