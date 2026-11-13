"""B3: masked-reconstruction (inpainting) pretraining of the CNN encoder on unlabeled maps.

Each unlabeled map (prepare_unlabeled.py) loses an angular sector exactly as the occlusion
perturbation does (wafer.occlude, mode "remove": both input channels go to zero inside the
sector), and the encoder learns, with a small decoder, to fill the sector back in. The loss
counts only the pixels of the removed dies. The encoder is SmallCNN.features, the same layers
the classifiers use, so its weights load straight into SmallCNN for fine-tuning and the frozen
specification and the regression suite apply to the fine-tuned models unchanged.

The unlabeled maps are 1.6 GB uncompressed; they are unpacked once into CACHE (outside OneDrive,
rebuilt from data/processed whenever it is missing) and memory-mapped by the loader workers.

  python pretrain_b3.py [--epochs 15] [--limit N] [--name b3_mr]   (--limit: subset, smoke test)
Outputs: models/<name>_seed0.pt (encoder + decoder state dict), results/b3/<name>.json (losses),
results/b3/<name>_examples.png (original / masked / reconstructed), <name>_run_config.json
"""
import argparse
import json
import sys
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts run with python -I

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from skimage.transform import resize
from torch import nn
from torch.utils.data import DataLoader, Dataset

import wafer
from runlog import RunConfig
from train_baselines import MODELS, SmallCNN
from wafer import ROOT

OUT = ROOT / "results" / "b3"
CACHE = Path.home() / "m209-cache"
SPLIT_SEED = 0  # the unlabeled set leaves out the lots of split_seed0's validation and test wafers


def unlabeled_arrays():
    """(maps_flat as a memory map, shapes, offsets), unpacking the npz into CACHE the first time."""
    flat_path = CACHE / "wm811k_unlabeled_flat.npy"
    z = np.load(wafer.PROCESSED / "wm811k_unlabeled.npz")
    if not flat_path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(flat_path, z["maps_flat"])
    return flat_path, z["shapes"], z["offsets"]


def masked_example(m, center_deg, width):
    """Input with the sector removed, the full map as target, and the share of each 64x64 pixel
    that lies on a removed die (the loss weight)."""
    occ = wafer.occlude(m, center_deg, width, mode="remove")
    removed = ((m > 0) & (occ == 0)).astype(np.float32)
    weight = resize(removed, (64, 64), order=1, anti_aliasing=True, preserve_range=True)
    return wafer.cnn_input(occ), wafer.cnn_input(m), weight[None].astype(np.float32)


class MaskedMaps(Dataset):
    """fixed=True draws the same sector for a map every epoch (validation). Otherwise the sector
    depends on (loader worker, map): the persistent workers keep their seed between epochs, so a
    map gets at most `workers` different sectors over the pretraining."""

    def __init__(self, flat_path, shapes, offsets, idx, width, fixed=False):
        self.flat_path, self.shapes, self.offsets, self.idx = flat_path, shapes, offsets, idx
        self.width, self.fixed, self.flat = width, fixed, None

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        if self.flat is None:  # opened in each worker
            self.flat = np.load(self.flat_path, mmap_mode="r")
        seed = [k] if self.fixed else [torch.initial_seed() % (1 << 32), k]
        rng = np.random.default_rng(seed)
        i = self.idx[k]
        m = np.asarray(self.flat[self.offsets[i]:self.offsets[i + 1]]).reshape(self.shapes[i])
        x, target, weight = masked_example(m, rng.uniform(0, 360), rng.uniform(*self.width))
        return torch.from_numpy(x), torch.from_numpy(target), torch.from_numpy(weight)


def decoder():
    """4 transposed convolutions, 4x4 -> 64x64."""
    def up(cin, cout):
        return nn.Sequential(nn.ConvTranspose2d(cin, cout, 4, stride=2, padding=1), nn.BatchNorm2d(cout), nn.ReLU())
    return nn.Sequential(up(128, 128), up(128, 64), up(64, 32), nn.ConvTranspose2d(32, 2, 4, stride=2, padding=1))


class MaskedRecon(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = SmallCNN().features
        self.decoder = decoder()

    def forward(self, x):
        return torch.sigmoid(self.decoder(self.encoder(x)))


def masked_mse(pred, target, weight):
    """Squared error on the removed dies only (both channels), averaged over the removed area."""
    return ((pred - target) ** 2 * weight).sum() / (weight.sum() * pred.shape[1]).clamp_min(1e-6)


def held_out(lots, share=50):
    """About 1 in `share` lots, chosen by a stable hash, for the pretraining validation loss."""
    return np.array([zlib.crc32(str(lot).encode()) % share == 0 for lot in lots])


@torch.no_grad()
def evaluate(model, dl, device):
    model.eval()
    num = den = 0.0
    for x, target, weight in dl:
        x, target, weight = x.to(device), target.to(device), weight.to(device)
        num += float(((model(x) - target) ** 2 * weight).sum())
        den += float(weight.sum()) * target.shape[1]
    return num / max(den, 1e-6)


@torch.no_grad()
def save_examples(model, ds, device, path, n=6):
    model.eval()
    items = [ds[k] for k in np.linspace(0, len(ds) - 1, n).astype(int)]
    x = torch.stack([it[0] for it in items]).to(device)
    pred = model(x).cpu().numpy()
    fig, axes = plt.subplots(3, n, figsize=(2 * n, 6))
    for j, (xi, ti, wi) in enumerate(items):
        # the loss constrains the output only inside the removed sector: show the input elsewhere
        filled = np.where(wi.numpy() > 0, pred[j], xi.numpy())
        # wafer area in grey, failing dies in black
        for row, img in enumerate([ti.numpy(), xi.numpy(), filled]):
            axes[row, j].imshow(0.5 * img[0] + 0.5 * img[1], cmap="gray_r", vmin=0, vmax=1)
            axes[row, j].axis("off")
    for row, label in enumerate(["original", "sector removed", "reconstructed"]):
        axes[row, 0].set_title(label, loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", type=float, nargs=2, default=[0.05, 0.3],
                    help="sector width range (share of the circle) for the removed sector")
    ap.add_argument("--limit", type=int, default=0, help="use only this many training maps (smoke test)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="b3_mr")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rc = RunConfig(OUT / f"{args.name}_run_config.json", args)
    torch.manual_seed(args.seed)
    t0 = time.time()

    flat_path, shapes, offsets = unlabeled_arrays()
    meta = pd.read_csv(wafer.PROCESSED / "wm811k_unlabeled.csv")
    val = held_out(meta["lot"])
    idx = {"train": np.flatnonzero(~val), "val": np.flatnonzero(val)}
    if args.limit:
        rng = np.random.default_rng(args.seed)
        idx = {"train": rng.choice(idx["train"], size=min(args.limit, len(idx["train"])), replace=False),
               "val": rng.choice(idx["val"], size=min(max(args.limit // 10, 64), len(idx["val"])), replace=False)}
    print(f"maps: train {len(idx['train']):,}, val {len(idx['val']):,} ({time.time() - t0:.0f}s)", flush=True)
    ds = {s: MaskedMaps(flat_path, shapes, offsets, idx[s], tuple(args.width), fixed=(s == "val")) for s in idx}
    # the validation slice is small: a quarter of the workers is enough (each worker holds ~0.7 GB)
    workers = {"train": args.workers, "val": max(1, args.workers // 4) if args.workers else 0}
    dl = {s: DataLoader(ds[s], batch_size=args.batch, shuffle=(s == "train"), num_workers=workers[s],
                        persistent_workers=workers[s] > 0) for s in ds}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MaskedRecon().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(dl["train"]))
    best, best_state, log = float("inf"), None, []
    for ep in range(args.epochs):
        model.train()
        te, total, seen = time.time(), 0.0, 0
        for x, target, weight in dl["train"]:
            x, target, weight = x.to(device), target.to(device), weight.to(device)
            loss = masked_mse(model(x), target, weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(x)
            seen += len(x)
        val_loss = evaluate(model, dl["val"], device)
        log.append({"epoch": ep, "train_loss": total / seen, "val_loss": val_loss, "seconds": time.time() - te})
        print(f"  epoch {ep:2d} loss {total / seen:.4f} val {val_loss:.4f} ({time.time() - te:.0f}s)", flush=True)
        if val_loss < best:
            best, best_state = val_loss, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    weights = MODELS / f"{args.name}_seed{SPLIT_SEED}.pt"
    torch.save(model.state_dict(), weights)
    save_examples(model, ds["val"], device, OUT / f"{args.name}_examples.png")
    res = {"train_maps": len(idx["train"]), "val_maps": len(idx["val"]), "width": args.width, "epochs": args.epochs,
           "best_val_loss": best, "log": log, "seconds": time.time() - t0}
    (OUT / f"{args.name}.json").write_text(json.dumps(res, indent=1))
    rc.save(weights=str(weights), best_val_loss=best, train_maps=len(idx["train"]))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
