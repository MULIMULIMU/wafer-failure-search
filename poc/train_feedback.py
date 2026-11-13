"""Second repair round, step 2: retrain with the failures the search found fed back in.

Same split, rows, architecture, sampler, schedule and perturbation augmentation as the model
whose failures were collected (train_robust.py). The one change: each training item is, with
probability --p-mined, replaced by a mined failure of the same class, i.e. a training-lot wafer
with exactly the perturbation on which the previous model failed (mine_failures.py), under its
original label. A new failure is drawn for the item in every epoch.

  --curriculum          feed the failures in order of difficulty (perturbation magnitude): the
                        third with the smallest magnitudes in the first third of the epochs, two
                        thirds in the second, all of them afterwards
  --fresh-augmentation  draw a new random perturbation every time an item is used. train_robust.py
                        seeds the draw with (loader-worker seed, item), and the workers are kept
                        alive and keep their seed between epochs, so there a map gets the same
                        perturbation whenever the same worker serves it: at most `workers`
                        different draws per map over the whole training. With --p-mined 0 this
                        flag alone gives the sensitivity check for that.

Model names: cnn_aug_<knobs>[_fr][_fd|_fdc][_m<k>]  (fr: fresh augmentation, fd: failures fed
back, fdc: fed back in order of difficulty). Outputs as train_robust.py.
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
from joblib import Parallel, delayed
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

import wafer
from runlog import RunConfig
from train_baselines import MODELS, SmallCNN, predict_cnn, report
from train_robust import KNOB_SETS, OUT, AugDataset, model_name, random_params, run_stem
from wafer import CLASSES, ROOT

FEEDBACK = ROOT / "results" / "feedback"
KNOBS = ["coarsen", "p_add", "p_drop", "occl_center", "occl_width"]
STAGE_QUANTILES = (1 / 3, 2 / 3)  # --curriculum: magnitude cuts between the three stages


def feedback_name(knobs, model_seed, fresh, p_mined, curriculum):
    name = f"cnn_aug_{knobs}" + ("_fr" if fresh else "")
    if p_mined:
        name += "_fdc" if curriculum else "_fd"
    return name + (f"_m{model_seed}" if model_seed else "")


class FreshAugDataset(AugDataset):
    """AugDataset with a new perturbation draw every time an item is used (one random generator
    per loader worker, seeded from the worker's seed)."""
    rng = None

    def __getitem__(self, i):
        if self.rng is None:
            self.rng = np.random.default_rng(torch.initial_seed() % (1 << 32))
        m = self.maps[i]
        if self.rng.random() < self.p_aug:
            pert = wafer.apply(m, random_params(self.rng, self.knobs), seed=int(self.rng.integers(1 << 31)))
            if wafer.validity(m, pert)["valid"]:
                m = pert
        return self.tensor_aug(torch.from_numpy(wafer.cnn_input(m))), self.y[i]


class FeedbackDataset(Dataset):
    """A training dataset in which an item is sometimes replaced by a mined failure of its class.
    Items come back as (input, label, magnitude of the mined failure, or -1 for a regular item)."""

    def __init__(self, base, mined, mined_maps, p_mined, stage_quantiles=()):
        self.base, self.mined_maps, self.p_mined = base, mined_maps, p_mined
        mined = mined.sort_values("magnitude")  # smallest perturbation first within each class
        self.pool = {int(c): g.to_dict("records") for c, g in mined.groupby("true")}
        cuts = [float(mined["magnitude"].quantile(q)) for q in stage_quantiles] + [np.inf]
        # limit[s, c]: how many of class c's failures stage s may use
        self.limit = torch.tensor([[sum(r["magnitude"] <= cut for r in self.pool.get(c, []))
                                    for c in range(len(CLASSES))] for cut in cuts])
        # set by the training loop; shared memory, so the loader workers see the current values
        self.stage = torch.zeros((), dtype=torch.long).share_memory_()
        self.epoch = torch.zeros((), dtype=torch.long).share_memory_()

    def __len__(self):
        return len(self.base)

    def set_epoch(self, epoch, epochs):
        self.epoch.fill_(epoch)
        self.stage.fill_(min(len(self.limit) - 1, epoch * len(self.limit) // epochs))

    def __getitem__(self, i):
        y = self.base.y[i]
        n = int(self.limit[int(self.stage), int(y)])
        # its own random stream, so the regular items are drawn exactly as without feedback
        pick = np.random.default_rng([torch.initial_seed() % (1 << 32), i, int(self.epoch)])
        if n and pick.random() < self.p_mined:
            r = self.pool[int(y)][int(pick.integers(n))]
            m = wafer.apply(self.mined_maps[int(r["wafer_id"])],
                            {**{k: r[k] for k in KNOBS}, "occl_mode": r["occl_mode"]}, seed=0)
            x = self.base.tensor_aug(torch.from_numpy(wafer.cnn_input(m)))
            return x, y, torch.tensor(float(r["magnitude"]))
        x, y = self.base[i]
        return x, y, torch.tensor(-1.0)


def load_mined(source):
    """The failures mined on exactly this model, one file per occlusion mode. (A pattern such as
    mined_<source>_*.csv would also pick up the other model seeds, e.g. cnn_aug_all_m1 for cnn_aug_all.)"""
    files = [f for f in (FEEDBACK / f"mined_{source}_{mode}.csv" for mode in wafer.OCCLUSION_MODES) if f.exists()]
    if not files:
        raise SystemExit(f"no mined failures for {source} in {FEEDBACK}; run mine_failures.py first")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--model-seed", type=int, default=0)
    ap.add_argument("--knobs", choices=[k for k in KNOB_SETS if k != "none"], default="all")
    ap.add_argument("--p-aug", type=float, default=0.5)
    ap.add_argument("--p-mined", type=float, default=0.1, help="share of items replaced by a mined failure; 0 = none")
    ap.add_argument("--source", default="", help="model whose mined failures are fed back (default: the same "
                                                 "recipe and model seed without feedback, e.g. cnn_aug_all_m1)")
    ap.add_argument("--curriculum", action="store_true")
    ap.add_argument("--fresh-augmentation", action="store_true")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if not args.p_mined and not args.fresh_augmentation:
        raise SystemExit("nothing to change: without --p-mined or --fresh-augmentation this is train_robust.py")
    name = feedback_name(args.knobs, args.model_seed, args.fresh_augmentation, args.p_mined, args.curriculum)
    OUT.mkdir(parents=True, exist_ok=True)
    stem = run_stem(name, args.split_seed)
    rc = RunConfig(OUT / f"{stem}_run_config.json", args)
    torch.manual_seed(args.model_seed)
    t0 = time.time()

    maps, meta = wafer.load_processed()
    split = pd.read_csv(wafer.PROCESSED / f"split_seed{args.split_seed}.csv")  # the baseline's exact rows
    rows = {s: np.flatnonzero((split["split"] == s) & split["used"]) for s in ("train", "val", "test")}
    y = meta["y"].to_numpy()
    X = {s: np.stack(Parallel(n_jobs=-1, batch_size=256)(delayed(wafer.cnn_input)(maps[i]) for i in rows[s]))
         for s in ("val", "test")}
    y_tr = y[rows["train"]]
    counts = np.bincount(y_tr, minlength=len(CLASSES)).astype(float)
    sample_w = (1.0 / np.sqrt(np.maximum(counts, 1)))[y_tr]
    g = torch.Generator().manual_seed(args.model_seed)
    sampler = WeightedRandomSampler(torch.from_numpy(sample_w), num_samples=len(y_tr), replacement=True, generator=g)
    base_cls = FreshAugDataset if args.fresh_augmentation else AugDataset
    ds = base_cls([maps[i] for i in rows["train"]], y_tr, KNOB_SETS[args.knobs], args.p_aug)
    pool = {}
    if args.p_mined:
        source = args.source or model_name(args.knobs, args.model_seed)
        mined = load_mined(source)
        not_train = set(mined["wafer_id"]) - set(rows["train"].tolist())
        if not_train:
            raise SystemExit(f"{len(not_train)} mined wafers are not training wafers of this split")
        ds = FeedbackDataset(ds, mined, {int(i): maps[int(i)] for i in mined["wafer_id"].unique()}, args.p_mined,
                             STAGE_QUANTILES if args.curriculum else ())
        pool = {"source": source, "failures": int(len(mined)), "wafers": int(mined["wafer_id"].nunique()),
                "by_class": {CLASSES[c]: len(v) for c, v in ds.pool.items()}, "stage_limits": ds.limit.tolist()}
        print(f"mined failures from {source}: {pool['failures']} on {pool['wafers']} wafers; by class {pool['by_class']}")
    dl = DataLoader(ds, batch_size=128, sampler=sampler, num_workers=args.workers, persistent_workers=args.workers > 0)
    print(f"{name}: rows { {s: len(r) for s, r in rows.items()} }; knobs {KNOB_SETS[args.knobs]}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SmallCNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=args.epochs * len(dl))
    loss_fn = nn.CrossEntropyLoss()
    best, best_state, log = -1.0, None, []
    for ep in range(args.epochs):
        if args.p_mined:
            ds.set_epoch(ep, args.epochs)
        model.train()
        te, total, n_mined, mag_sum = time.time(), 0.0, 0, 0.0
        for batch in dl:
            xb, yb = batch[0].to(device), batch[1].to(device)
            if args.p_mined:
                fed = batch[2] >= 0
                n_mined += int(fed.sum())
                mag_sum += float(batch[2][fed].sum())
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(yb)
        f1 = f1_score(y[rows["val"]], predict_cnn(model, X["val"], device).argmax(1), average="macro")
        log.append({"epoch": ep, "train_loss": total / len(y_tr), "val_macro_f1": float(f1), "mined_items": n_mined,
                    "mined_mean_magnitude": mag_sum / n_mined if n_mined else None})
        fed_note = f" fed back {n_mined} (mean magnitude {mag_sum / max(n_mined, 1):.2f})" if args.p_mined else ""
        print(f"  epoch {ep:2d} loss {total / len(y_tr):.3f} val macro-F1 {f1:.3f}{fed_note} ({time.time() - te:.0f}s)", flush=True)
        if f1 > best:  # model selection on clean validation data, as for every other model
            best, best_state = f1, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    weights = MODELS / f"{name}_seed{args.split_seed}.pt"
    torch.save(model.state_dict(), weights)
    res = report(name, y[rows["test"]], predict_cnn(model, X["test"], device).argmax(1))
    res.update({"knobs": KNOB_SETS[args.knobs], "p_aug": args.p_aug, "p_mined": args.p_mined, "curriculum": args.curriculum,
                "fresh_augmentation": args.fresh_augmentation, "mined": pool, "epochs": args.epochs, "log": log,
                "best_val_macro_f1": best, "seconds": time.time() - t0})
    (OUT / f"{stem}.json").write_text(json.dumps(res, indent=1))
    rc.save(model=name, weights=str(weights), test_macro_f1=res["macro_f1"], best_val_macro_f1=best)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
