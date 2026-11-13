"""B3 reconstruction error as a review signal that does not come from the classifier.

For each map the classifier sees (clean and the three stress conditions), the circle is cut into
8 equal sectors (centres 22.5, 67.5, ... degrees, each 1/8 of the circle). Each sector in turn is
removed with wafer.occlude (mode "remove") and filled back in by the masked-reconstruction model
(pretrain_b3.py). The score is the squared error on the removed dies, summed over the 8 passes and
divided by the total weight of the removed dies (and by the 2 channels, as in the pretraining
loss). A larger score means the map looks less like the maps the model was pretrained on.
Dies that lie exactly on a sector boundary are removed in both neighbouring sectors.

The whole-map error is not used: the pretraining loss only constrains the removed sector, so the
model's output elsewhere is arbitrary.

  python recon_signal.py score
      scores on the operating-point evaluation wafers (the wafers and perturbations of
      operating_points.py cache) -> results/analysis/recon_test.npz
  python recon_signal.py compare
      for every CNN in the operating-point caches and each condition, with 10% of the maps sent to
      review: escape rate when review goes by reconstruction error, by the CNN's own uncertainty
      (top probability, entropy), half by each, or at random; and how well each signal ranks the
      CNN's wrong answers first (AUROC) -> results/analysis/recon_signal.csv
"""
import argparse
import json
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts run with python -I

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from skimage.transform import resize
from sklearn.metrics import roc_auc_score

import operating_points as op
import wafer
from feasibility import perturb_all
from pretrain_b3 import MaskedRecon
from robustness_grid import eval_set
from runlog import RunConfig
from train_baselines import MODELS
from wafer import ROOT

OUT = ROOT / "results" / "analysis"
N_SECTORS = 8
CONDITIONS = [("p_add", 0)] + op.STRESS


def sector_examples(m):
    """The map with each of the N_SECTORS sectors removed in turn: (inputs, targets, weights),
    shapes (N, 2, 64, 64), (N, 2, 64, 64), (N, 1, 64, 64). Same construction as
    pretrain_b3.masked_example, written with numpy only so that the worker processes that
    prepare the inputs do not have to load torch."""
    target = wafer.cnn_input(m)
    xs, ws = [], []
    for k in range(N_SECTORS):
        occ = wafer.occlude(m, (k + 0.5) * 360.0 / N_SECTORS, 1.0 / N_SECTORS, mode="remove")
        removed = ((m > 0) & (occ == 0)).astype(np.float32)
        ws.append(resize(removed, (64, 64), order=1, anti_aliasing=True, preserve_range=True)[None].astype(np.float32))
        xs.append(wafer.cnn_input(occ))
    return np.stack(xs), np.stack([target] * N_SECTORS), np.stack(ws)


def weighted_error(pred, target, weight):
    """Per map: squared error on the removed dies over all passes / (removed weight * channels).
    pred, target: (maps, passes, C, H, W); weight: (maps, passes, 1, H, W)."""
    num = ((pred - target) ** 2 * weight).sum(axis=(1, 2, 3, 4))
    den = weight.sum(axis=(1, 2, 3, 4)) * pred.shape[2]
    return num / np.maximum(den, 1e-6)


@torch.no_grad()
def recon_scores(model, maps, device, batch=64):
    ex = Parallel(n_jobs=4, batch_size=32)(delayed(sector_examples)(m) for m in maps)
    x, target, weight = (np.stack(a) for a in zip(*ex))  # (maps, N_SECTORS, ., 64, 64)
    model.eval()
    pred = []
    for i in range(0, len(x), batch):
        xb = torch.from_numpy(x[i:i + batch]).flatten(0, 1).to(device)
        pred.append(model(xb).cpu().numpy().reshape(-1, N_SECTORS, *x.shape[2:]))
    return weighted_error(np.concatenate(pred), target, weight)


def score(args):
    OUT.mkdir(parents=True, exist_ok=True)
    rc = RunConfig(OUT / "run_config_recon.json", args)
    main = json.loads((OUT / "run_config_cache.json").read_text(encoding="utf-8"))["args"]
    maps, y, idx = eval_set(main["per_class"], main["seed"])  # the wafers of the operating-point cache
    centers = np.random.default_rng(main["seed"]).uniform(0, 360, size=len(maps))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MaskedRecon().to(device)
    model.load_state_dict(torch.load(MODELS / args.weights, map_location=device))
    store = {"y": np.asarray(y)}
    for knob, level in CONDITIONS:
        s = recon_scores(model, perturb_all(maps, knob, level, centers), device)
        store[op.key(knob, level)] = s.astype(np.float32)
        print(f"{knob} {level}: mean score {s.mean():.4f}, 90th percentile {np.quantile(s, 0.9):.4f}", flush=True)
    np.savez_compressed(OUT / "recon_test.npz", **store)
    rc.save(weights=args.weights, wafers=[int(i) for i in idx], outputs=["recon_test.npz"])


def top_share(score_, k, exclude=None):
    """Boolean mask of the k highest scores, optionally only among maps not in `exclude`.
    Same ordering as operating_points.review_sets, so the gate columns match trigger*.csv."""
    order = np.argsort(-score_)
    if exclude is not None:
        order = order[~exclude[order]]
    mask = np.zeros(len(score_), bool)
    mask[order[:k]] = True
    return mask


def half_and_half(recon, uncertainty, k):
    """The k // 2 highest reconstruction errors, then the most uncertain of the rest up to k."""
    first = top_share(recon, k // 2)
    return first | top_share(uncertainty, k - k // 2, exclude=first)


def auroc(labels, score_):
    return roc_auc_score(labels, score_) if labels.any() and (~labels).any() else np.nan


def compare(args):
    store = op.load("test")
    recon = np.load(OUT / "recon_test.npz")
    y = store["y"]
    if not np.array_equal(y, recon["y"]):
        raise ValueError("recon_test.npz was built on different wafers than the operating-point cache")
    temps = json.loads((OUT / "uncertainty_choice.json").read_text())["temperatures"]
    k = int(round(args.share * len(y)))
    rows = []
    for m in [m for m in op.models_in(store) if m != "svm"]:
        for knob, level in op.STRESS + [("p_add", 0)]:
            sig, pred = op.signals(store, m, knob, level, temps.get(m, 1.0))
            r = recon[op.key(knob, level)]
            err = pred != y
            # the same random-deferral draws as operating_points.py trigger
            rng = np.random.default_rng([args.seed, zlib.crc32(op.key(m, knob, level).encode())])
            rand = []
            for _ in range(20):
                mask = np.zeros(len(y), bool)
                mask[rng.choice(len(y), size=k, replace=False)] = True
                rand.append(op._escape(pred, y, mask))
            row = {"model": m, "family": op.family(m), "knob": knob, "level": level, "review_share": k / len(y),
                   "escape_no_review": op._escape(pred, y, np.zeros(len(y), bool)),
                   "escape_random": float(np.mean(rand)),
                   "escape_recon": op._escape(pred, y, top_share(r, k)),
                   "auroc_error_recon": auroc(err, r)}
            for name in ("msp", "entropy"):
                row[f"escape_gate_{name}"] = op._escape(pred, y, top_share(sig[name], k))
                row[f"escape_half_{name}"] = op._escape(pred, y, half_and_half(r, sig[name], k))
                row[f"auroc_error_{name}"] = auroc(err, sig[name])
                row[f"half_{name}_within_5pct"] = bool(row[f"escape_half_{name}"] <= args.max_escape)
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "recon_signal.csv", index=False)
    cols = ["escape_no_review", "escape_random", "escape_gate_msp", "escape_recon", "escape_half_msp",
            "auroc_error_msp", "auroc_error_recon"]
    print(df.groupby(["family", "knob", "level"])[cols].mean().round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--weights", default="b3_mr_seed0.pt", help="masked-reconstruction weights in models/")
    c = sub.add_parser("compare")
    c.add_argument("--share", type=float, default=0.10)
    c.add_argument("--max-escape", type=float, default=0.05)
    c.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    {"score": score, "compare": compare}[args.cmd](args)


if __name__ == "__main__":
    main()
