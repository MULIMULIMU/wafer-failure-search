"""The "fix" step: retrain the CNN with perturbation augmentation.

Same split, rows, architecture, sampler and schedule as the baseline CNN (train_baselines.py);
the only change is that each training map is, with probability --p-aug, perturbed on the fly
before it is turned into the 64x64 input. Perturbed maps that fail wafer.validity are replaced
by the original, so the network is never taught a label the map no longer deserves.

  --knobs all          noise, missed failures, coarsening, both occlusion modes
  --knobs no_<type>    all but one type (noise, drop, coarsen, occl): leave-one-out, so that
                       type is a held-out perturbation
  --knobs only_<type>  a single type: with the leave-one-out models this gives the full
                       train-type x test-type cross-evaluation matrix
  --knobs none         no perturbation augmentation: the baseline recipe with another model seed
  --init <weights>     start the convolutional layers from a pretrained encoder (B3: the
                       masked-reconstruction weights from pretrain_b3.py); everything else as above
  --arch resnet18      the same recipe with the larger network (train_baselines.ResNet18): a second
                       device under test, to see which results depend on the small CNN

The data split is fixed by --split-seed; --model-seed only changes initialisation, sampling
and augmentation draws, so models with different model seeds are comparable.
Model names: cnn_aug_<knobs>[_m<k>] (cnn[_m<k>] for --knobs none); model seed 0 has no suffix.
With --init the names start with cnn_b3 (cnn_b3[_m<k>], cnn_b3_aug_<knobs>[_m<k>]).
With --arch resnet18 they start with resnet18 (resnet18[_m<k>], resnet18_aug_<knobs>[_m<k>]).
With --min-dies N, _ge<N> comes before the seed (cnn_ge1000_m1, cnn_aug_all_ge1000): models trained
only on wafers with at least N dies, for the test on wafers with a coarser die grid (size_shift.py).
Outputs: models/<name>_seed<split>.pt, results/training/<name>.json and <name>_run_config.json
(for a data split other than 0 the two result files are called <name>_split<k>...)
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
import torchvision.transforms.v2 as T
from joblib import Parallel, delayed
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

import wafer
from runlog import RunConfig
from train_baselines import MODELS, NETWORKS, predict_cnn, report
from wafer import BOUNDS, CLASSES, ROOT

OUT = ROOT / "results" / "training"
ALL_KNOBS = ("p_add", "p_drop", "coarsen", "occl")
KNOB_SETS = {
    "all": ALL_KNOBS,
    "no_noise": ("p_drop", "coarsen", "occl"),
    "no_drop": ("p_add", "coarsen", "occl"),
    "no_coarsen": ("p_add", "p_drop", "occl"),
    "no_occl": ("p_add", "p_drop", "coarsen"),
    # single-type models: with the leave-one-out ones they give the full train-type x test-type
    # cross-evaluation matrix (generalization gap, A1 in the v4.1 plan)
    "only_noise": ("p_add",),
    "only_drop": ("p_drop",),
    "only_coarsen": ("coarsen",),
    "only_occl": ("occl",),
    "none": (),
}


def model_name(knobs, model_seed, escape_weight=0.0, pretrained=False, arch="cnn", min_dies=0):
    stem = "cnn_b3" if pretrained else arch
    base = stem if knobs == "none" else f"{stem}_aug_{knobs}"
    if escape_weight:
        base += f"_ew{escape_weight:g}"
    if min_dies:
        base += f"_ge{min_dies}"
    return base + (f"_m{model_seed}" if model_seed else "")


def split_rows(split, n_die, min_dies=0):
    """Row numbers of the train / val / test wafers of a split file. With min_dies, only the wafers
    with at least that many dies: a model that has never seen a wafer with a coarser die grid."""
    keep = split["used"].to_numpy() & (np.asarray(n_die) >= min_dies)
    return {s: np.flatnonzero((split["split"] == s).to_numpy() & keep) for s in ("train", "val", "test")}


def run_stem(name, split_seed):
    """File name stem of the training results: the model name, plus the data split when it is not
    split 0, so that the models of another split do not overwrite the results of split 0."""
    return name if split_seed == 0 else f"{name}_split{split_seed}"


NONE = wafer.CLASS_TO_ID["none"]


def load_encoder(model, path):
    """Copy the encoder of a pretrain_b3.py checkpoint into model.features (strict: same layers)."""
    state = torch.load(path, map_location="cpu")
    model.features.load_state_dict({k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")})


def escape_penalty(logits, y):
    """Mean probability given to 'none' on defect wafers: pushes against escapes. The confidence
    gate cannot catch confident escapes (missed failures make a defect wafer look clean), so the
    second repair round also tries penalising them in training (--escape-weight)."""
    defect = y != NONE
    if not defect.any():
        return logits.new_zeros(())
    return torch.softmax(logits, 1)[defect, NONE].mean()


def random_params(rng, knobs):
    """Each allowed knob is switched on independently, at a uniform level within BOUNDS."""
    p = {}
    if "p_add" in knobs and rng.random() < 0.4:
        p["p_add"] = rng.uniform(0, BOUNDS["p_add"])
    if "p_drop" in knobs and rng.random() < 0.4:
        p["p_drop"] = rng.uniform(0, BOUNDS["p_drop"])
    if "coarsen" in knobs and rng.random() < 0.3:
        p["coarsen"] = int(rng.integers(2, BOUNDS["coarsen"] + 1))
    if "occl" in knobs and rng.random() < 0.4:
        p.update(occl_center=rng.uniform(0, 360), occl_width=rng.uniform(0, BOUNDS["occl_width"]),
                 occl_mode=str(rng.choice(wafer.OCCLUSION_MODES)))
    return p


class AugDataset(Dataset):
    def __init__(self, maps, y, knobs, p_aug):
        self.maps, self.y, self.knobs, self.p_aug = maps, torch.from_numpy(y), knobs, p_aug
        self.tensor_aug = T.Compose([T.RandomRotation(180), T.RandomHorizontalFlip()])  # as the baseline

    def __len__(self):
        return len(self.maps)

    def __getitem__(self, i):
        # One draw per (loader worker, item). The workers are kept alive between epochs
        # (persistent_workers) and keep their seed, so a map gets the same perturbation whenever the
        # same worker serves it: at most `workers` different draws per map over the whole training.
        # train_feedback.py --fresh-augmentation redraws every time (sensitivity check).
        rng = np.random.default_rng([torch.initial_seed() % (1 << 32), i])
        m = self.maps[i]
        if rng.random() < self.p_aug:
            pert = wafer.apply(m, random_params(rng, self.knobs), seed=int(rng.integers(1 << 31)))
            if wafer.validity(m, pert)["valid"]:
                m = pert
        return self.tensor_aug(torch.from_numpy(wafer.cnn_input(m))), self.y[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-seed", type=int, default=0, help="which data split (split_seed<k>.csv)")
    ap.add_argument("--model-seed", type=int, default=0, help="initialisation / sampling / augmentation seed")
    ap.add_argument("--knobs", choices=KNOB_SETS, default="all")
    ap.add_argument("--p-aug", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--escape-weight", type=float, default=0.0,
                    help="weight of the escape penalty (mean P(none) on defect wafers); 0 = plain cross-entropy")
    ap.add_argument("--init", default="", help="pretrained encoder weights (pretrain_b3.py output)")
    ap.add_argument("--arch", choices=NETWORKS, default="cnn", help="the network (train_baselines.NETWORKS)")
    ap.add_argument("--min-dies", type=int, default=0,
                    help="train, validate and test only on wafers with at least this many dies (size_shift.py)")
    args = ap.parse_args()
    if args.init and args.arch != "cnn":
        ap.error("--init: the pretrained encoder has the layers of the small CNN")
    if args.knobs == "none":
        args.p_aug = 0.0
    name = model_name(args.knobs, args.model_seed, args.escape_weight, pretrained=bool(args.init), arch=args.arch,
                      min_dies=args.min_dies)
    OUT.mkdir(parents=True, exist_ok=True)
    stem = run_stem(name, args.split_seed)
    rc = RunConfig(OUT / f"{stem}_run_config.json", args)
    torch.manual_seed(args.model_seed)
    t0 = time.time()

    maps, meta = wafer.load_processed()
    split = pd.read_csv(wafer.PROCESSED / f"split_seed{args.split_seed}.csv")  # the baseline's exact rows
    rows = split_rows(split, meta["n_die"], args.min_dies)
    y = meta["y"].to_numpy()
    X = {s: np.stack(Parallel(n_jobs=-1, batch_size=256)(delayed(wafer.cnn_input)(maps[i]) for i in rows[s]))
         for s in ("val", "test")}
    print(f"rows: { {s: len(r) for s, r in rows.items()} }; knobs {KNOB_SETS[args.knobs]}")

    y_tr = y[rows["train"]]
    counts = np.bincount(y_tr, minlength=len(CLASSES)).astype(float)
    sample_w = (1.0 / np.sqrt(np.maximum(counts, 1)))[y_tr]
    g = torch.Generator().manual_seed(args.model_seed)
    sampler = WeightedRandomSampler(torch.from_numpy(sample_w), num_samples=len(y_tr), replacement=True, generator=g)
    ds = AugDataset([maps[i] for i in rows["train"]], y_tr, KNOB_SETS[args.knobs], args.p_aug)
    dl = DataLoader(ds, batch_size=128, sampler=sampler, num_workers=args.workers, persistent_workers=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = NETWORKS[args.arch]()
    if args.init:
        load_encoder(model, args.init)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=args.epochs * len(dl))
    loss_fn = nn.CrossEntropyLoss()
    best, best_state, log = -1.0, None, []
    for ep in range(args.epochs):
        model.train()
        te, total = time.time(), 0.0
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            if args.escape_weight:
                loss = loss + args.escape_weight * escape_penalty(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(yb)
        f1 = f1_score(y[rows["val"]], predict_cnn(model, X["val"], device).argmax(1), average="macro")
        log.append({"epoch": ep, "train_loss": total / len(y_tr), "val_macro_f1": float(f1)})
        print(f"  epoch {ep:2d} loss {total / len(y_tr):.3f} val macro-F1 {f1:.3f} ({time.time() - te:.0f}s)", flush=True)
        if f1 > best:  # model selection on clean validation data, as for the baseline
            best, best_state = f1, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    weights = MODELS / f"{name}_seed{args.split_seed}.pt"
    torch.save(model.state_dict(), weights)
    res = report(name, y[rows["test"]], predict_cnn(model, X["test"], device).argmax(1))
    res.update({"knobs": KNOB_SETS[args.knobs], "p_aug": args.p_aug, "epochs": args.epochs, "log": log,
                "init": args.init, "best_val_macro_f1": best, "seconds": time.time() - t0})
    (OUT / f"{stem}.json").write_text(json.dumps(res, indent=1))
    rc.save(model=name, weights=str(weights), test_macro_f1=res["macro_f1"], best_val_macro_f1=best)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
