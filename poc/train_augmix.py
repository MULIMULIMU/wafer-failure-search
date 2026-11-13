"""B1: AugMix-style augmentation with a Jensen-Shannon consistency loss (Hendrycks et al., 2020),
adapted to wafer maps. Same split, rows, architecture, sampler and schedule as train_robust.py.

For each training map, two AugMix views are built: `width` chains, each applying 1-`depth` random
perturbations from the allowed types to the die map (perturbed maps that fail wafer.validity fall
back to the original); the chains' 64x64 inputs are mixed with Dirichlet weights, and the mixture
is blended with the clean input using a Beta(1, 1) weight. The loss is cross-entropy on the clean
input plus `jsd_weight` times the Jensen-Shannon divergence between the predictions on the clean
input and the two views.

  --knobs all | no_noise | no_drop | no_coarsen | no_occl   (leave-one-out, as in train_robust.py)
  --fresh-augmentation   build two new views every time a map is used. Without it a map gets the
                         same pair of views whenever the same loader worker serves it (see
                         AugMixDataset): at most `workers` different pairs over the whole
                         training. With it this is the sensitivity check for that.

Model names: cnn_augmix_<knobs>[_fr][_m<k>] (fr: fresh augmentation).
Outputs: models/<name>_seed<split>.pt, results/training/<name>.json (as train_robust.py)
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts run with python -I

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision.transforms.v2 as T
from joblib import Parallel, delayed
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

import wafer
from runlog import RunConfig
from train_baselines import MODELS, SmallCNN, predict_cnn, report
from train_robust import KNOB_SETS, OUT, run_stem
from wafer import BOUNDS, CLASSES


def random_op(rng, knob):
    """One perturbation of the given type at a uniform level within BOUNDS."""
    if knob == "p_add":
        return {"p_add": rng.uniform(0, BOUNDS["p_add"])}
    if knob == "p_drop":
        return {"p_drop": rng.uniform(0, BOUNDS["p_drop"])}
    if knob == "coarsen":
        return {"coarsen": int(rng.integers(2, BOUNDS["coarsen"] + 1))}
    return {"occl_center": rng.uniform(0, 360), "occl_width": rng.uniform(0, BOUNDS["occl_width"]),
            "occl_mode": str(rng.choice(wafer.OCCLUSION_MODES))}


def chain(m, rng, knobs, depth):
    """Apply 1..depth random perturbations in sequence; keep the result only if it stays valid."""
    out = m
    for _ in range(int(rng.integers(1, depth + 1))):
        out = wafer.apply(out, random_op(rng, str(rng.choice(knobs))), seed=int(rng.integers(1 << 31)))
    return out if wafer.validity(m, out)["valid"] else m


def augmix_input(m, rng, knobs, width=3, depth=3, alpha=1.0):
    w = rng.dirichlet([alpha] * width).astype(np.float32)
    mix = sum(wi * wafer.cnn_input(chain(m, rng, knobs, depth)) for wi in w)
    b = np.float32(rng.beta(alpha, alpha))
    return (b * wafer.cnn_input(m) + (1 - b) * mix).astype(np.float32)


def augmix_name(knobs, model_seed, fresh=False):
    return f"cnn_augmix_{knobs}" + ("_fr" if fresh else "") + (f"_m{model_seed}" if model_seed else "")


class AugMixDataset(Dataset):
    def __init__(self, maps, y, knobs, fresh=False):
        self.maps, self.y, self.knobs, self.fresh = maps, torch.from_numpy(y), knobs, fresh
        self.geo = T.Compose([T.RandomRotation(180), T.RandomHorizontalFlip()])  # as the baseline
        self.rng = None  # fresh: one generator per loader worker, made on first use in the worker

    def __len__(self):
        return len(self.maps)

    def __getitem__(self, i):
        if self.fresh:  # a new pair of views every time
            if self.rng is None:
                self.rng = np.random.default_rng(torch.initial_seed() % (1 << 32))
            rng = self.rng
        else:
            # one draw per (loader worker, item), as in train_robust.AugDataset: the persistent workers
            # keep their seed, so a map gets at most `workers` different pairs of views over the training
            rng = np.random.default_rng([torch.initial_seed() % (1 << 32), i])
        m = self.maps[i]
        views = [wafer.cnn_input(m), augmix_input(m, rng, self.knobs), augmix_input(m, rng, self.knobs)]
        stacked = self.geo(torch.from_numpy(np.stack(views)).flatten(0, 1))  # same geometry for all views
        return stacked.view(3, 2, 64, 64), self.y[i]


def jsd(logits_list):
    probs = [F.softmax(z, 1) for z in logits_list]
    mean = torch.clamp(sum(probs) / len(probs), 1e-7, 1).log()
    return sum(F.kl_div(mean, p, reduction="batchmean") for p in probs) / len(probs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--model-seed", type=int, default=0)
    ap.add_argument("--knobs", choices=[k for k in KNOB_SETS if k == "all" or k.startswith("no_")], default="all")
    ap.add_argument("--jsd-weight", type=float, default=12.0)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--fresh-augmentation", action="store_true")
    args = ap.parse_args()
    name = augmix_name(args.knobs, args.model_seed, args.fresh_augmentation)
    stem = run_stem(name, args.split_seed)
    OUT.mkdir(parents=True, exist_ok=True)
    rc = RunConfig(OUT / f"{stem}_run_config.json", args)
    torch.manual_seed(args.model_seed)
    t0 = time.time()

    maps, meta = wafer.load_processed()
    split = pd.read_csv(wafer.PROCESSED / f"split_seed{args.split_seed}.csv")
    rows = {s: np.flatnonzero((split["split"] == s) & split["used"]) for s in ("train", "val", "test")}
    y = meta["y"].to_numpy()
    X = {s: np.stack(Parallel(n_jobs=-1, batch_size=256)(delayed(wafer.cnn_input)(maps[i]) for i in rows[s]))
         for s in ("val", "test")}
    y_tr = y[rows["train"]]
    counts = np.bincount(y_tr, minlength=len(CLASSES)).astype(float)
    g = torch.Generator().manual_seed(args.model_seed)
    sampler = WeightedRandomSampler(torch.from_numpy((1.0 / np.sqrt(np.maximum(counts, 1)))[y_tr]),
                                    num_samples=len(y_tr), replacement=True, generator=g)
    ds = AugMixDataset([maps[i] for i in rows["train"]], y_tr, KNOB_SETS[args.knobs], args.fresh_augmentation)
    dl = DataLoader(ds, batch_size=128, sampler=sampler, num_workers=args.workers, persistent_workers=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SmallCNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=args.epochs * len(dl))
    ce = nn.CrossEntropyLoss()
    best, best_state, log = -1.0, None, []
    for ep in range(args.epochs):
        model.train()
        te, total = time.time(), 0.0
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            n = len(yb)
            logits = model(xb.view(-1, 2, 64, 64)).view(n, 3, -1)
            loss = ce(logits[:, 0], yb) + args.jsd_weight * jsd([logits[:, 0], logits[:, 1], logits[:, 2]])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * n
        f1 = f1_score(y[rows["val"]], predict_cnn(model, X["val"], device).argmax(1), average="macro")
        log.append({"epoch": ep, "train_loss": total / len(y_tr), "val_macro_f1": float(f1)})
        print(f"  epoch {ep:2d} loss {total / len(y_tr):.3f} val macro-F1 {f1:.3f} ({time.time() - te:.0f}s)", flush=True)
        if f1 > best:
            best, best_state = f1, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    weights = MODELS / f"{name}_seed{args.split_seed}.pt"
    torch.save(model.state_dict(), weights)
    res = report(name, y[rows["test"]], predict_cnn(model, X["test"], device).argmax(1))
    res.update({"knobs": KNOB_SETS[args.knobs], "jsd_weight": args.jsd_weight, "epochs": args.epochs, "log": log,
                "fresh_augmentation": args.fresh_augmentation, "best_val_macro_f1": best,
                "seconds": time.time() - t0})
    (OUT / f"{stem}.json").write_text(json.dumps(res, indent=1))
    rc.save(model=name, weights=str(weights), test_macro_f1=res["macro_f1"], best_val_macro_f1=best)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
