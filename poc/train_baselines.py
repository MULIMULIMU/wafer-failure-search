"""Proof of concept, step 1: train the two baselines with a lot-aware split.

- Wu (2015) 59 features + RBF SVM (probability outputs via Platt scaling)
- a small CNN on 64x64 two-channel inputs, rotation/flip augmentation (as in Kang & Kang 2021)

For speed the 'none' class is subsampled; every other class is used in full.
Outputs: data/processed/split_seed{seed}.csv, models/, results/baselines/.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts run with python -I

import joblib
import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import torchvision.transforms.v2 as T

import wafer
from wafer import CLASSES, ROOT

MODELS = ROOT / "models"
OUT = ROOT / "results" / "baselines"


class SmallCNN(nn.Module):
    def __init__(self, n_classes=9):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
                                 nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
                                 nn.MaxPool2d(2))

        self.features = nn.Sequential(block(2, 32), block(32, 64), block(64, 128), block(128, 128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


class ResidualBlock(nn.Module):
    """Two 3x3 convolutions with a skip connection (the basic block of ResNet-18)."""

    def __init__(self, cin, cout, stride):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(),
                                  nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout))
        self.skip = nn.Identity()
        if stride != 1 or cin != cout:
            self.skip = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        return torch.relu(self.body(x) + self.skip(x))


class ResNet18(nn.Module):
    """A second, larger device under test: the ResNet-18 layout (4 stages of 2 residual blocks,
    widths 64 to 512) with a 3x3 stem and no downsampling before the first stage, as is usual for
    small inputs. 11.2 million parameters, 19 times the small CNN; the head is the small CNN's."""

    def __init__(self, n_classes=9, widths=(64, 128, 256, 512)):
        super().__init__()
        layers = [nn.Conv2d(2, widths[0], 3, padding=1, bias=False), nn.BatchNorm2d(widths[0]), nn.ReLU()]
        cin = widths[0]
        for i, w in enumerate(widths):
            layers += [ResidualBlock(cin, w, 1 if i == 0 else 2), ResidualBlock(w, w, 1)]
            cin = w
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(cin, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


NETWORKS = {"cnn": SmallCNN, "resnet18": ResNet18}


def network(name):
    """The network a model name stands for: the part of the name before the first underscore
    (cnn_aug_all_m1 -> the small CNN, resnet18_aug_all -> ResNet-18)."""
    kind = name.split("_")[0]
    if kind not in NETWORKS:
        raise ValueError(f"{name}: a model name starts with one of {sorted(NETWORKS)}")
    return NETWORKS[kind]()


class MapDataset(Dataset):
    def __init__(self, X, y, augment=False):
        self.X, self.y = torch.from_numpy(X), torch.from_numpy(y)
        self.aug = T.Compose([T.RandomRotation(180), T.RandomHorizontalFlip()]) if augment else None

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.X[i]
        return (self.aug(x) if self.aug else x), self.y[i]


def choose_rows(meta, split, rng, none_cap):
    """Rows used per split: every non-'none' wafer plus a capped sample of 'none'."""
    rows = {}
    for s, cap in none_cap.items():
        idx = np.flatnonzero(split == s)
        none = idx[meta["label"].to_numpy()[idx] == "none"]
        keep = idx[meta["label"].to_numpy()[idx] != "none"]
        none = rng.choice(none, size=min(cap, len(none)), replace=False)
        rows[s] = np.sort(np.concatenate([keep, none]))
    return rows


def cap_per_class(idx, y, cap, rng):
    out = []
    for c in np.unique(y[idx]):
        members = idx[y[idx] == c]
        out.append(rng.choice(members, size=min(cap, len(members)), replace=False))
    return np.sort(np.concatenate(out))


def report(name, y_true, y_pred):
    f1 = f1_score(y_true, y_pred, average="macro", labels=range(len(CLASSES)))
    acc = float((y_true == y_pred).mean())
    rep = classification_report(y_true, y_pred, labels=range(len(CLASSES)), target_names=CLASSES,
                                zero_division=0, output_dict=True)
    cm = confusion_matrix(y_true, y_pred, labels=range(len(CLASSES)))
    print(f"[{name}] test macro-F1 {f1:.3f}  accuracy {acc:.3f}")
    return {"macro_f1": float(f1), "accuracy": acc, "per_class": rep, "confusion": cm.tolist()}


def train_cnn(X_tr, y_tr, X_va, y_va, device, epochs, seed):
    torch.manual_seed(seed)
    model = SmallCNN().to(device)
    counts = np.bincount(y_tr, minlength=len(CLASSES)).astype(float)
    sample_w = (1.0 / np.sqrt(np.maximum(counts, 1)))[y_tr]  # soften the imbalance, don't erase it
    sampler = WeightedRandomSampler(torch.from_numpy(sample_w), num_samples=len(y_tr), replacement=True)
    dl_tr = DataLoader(MapDataset(X_tr, y_tr, augment=True), batch_size=128, sampler=sampler)
    dl_va = DataLoader(MapDataset(X_va, y_va), batch_size=512)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * len(dl_tr))
    loss_fn = nn.CrossEntropyLoss()
    best, best_state, log = -1.0, None, []
    for ep in range(epochs):
        model.train()
        t0, total = time.time(), 0.0
        for xb, yb in dl_tr:
            xb, yb = xb.to(device), yb.to(device)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(yb)
        pred = predict_cnn(model, X_va, device).argmax(1)
        f1 = f1_score(y_va, pred, average="macro")
        log.append({"epoch": ep, "train_loss": total / len(y_tr), "val_macro_f1": float(f1)})
        print(f"  epoch {ep:2d} loss {total / len(y_tr):.3f} val macro-F1 {f1:.3f} ({time.time() - t0:.0f}s)")
        if f1 > best:
            best, best_state = f1, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, log


@torch.no_grad()
def predict_cnn(model, X, device, batch=1024):
    model.eval()
    out = [torch.softmax(model(torch.from_numpy(X[i:i + batch]).to(device)), 1).cpu().numpy()
           for i in range(0, len(X), batch)]
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--svm-cap", type=int, default=1500, help="max training wafers per class for the SVM")
    ap.add_argument("--epochs", type=int, default=20)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    MODELS.mkdir(exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    maps, meta = wafer.load_processed()
    ok = (meta["die_size"] > 100) & (meta["h"] >= 10) & (meta["w"] >= 10)
    print(f"loaded {len(meta):,} labeled wafers; {ok.sum():,} pass the size filter ({time.time() - t0:.0f}s)")
    split = wafer.lot_split(meta, seed=args.seed)
    split[~ok.to_numpy()] = "excluded"
    rows = choose_rows(meta, split, rng, {"train": 20000, "val": 3000, "test": 3000})
    y = meta["y"].to_numpy()

    split_table = pd.DataFrame({"id": meta["id"], "lot": meta["lot"], "label": meta["label"], "split": split})
    split_table["used"] = False
    for s in rows:
        split_table.loc[rows[s], "used"] = True
    split_table.to_csv(wafer.PROCESSED / f"split_seed{args.seed}.csv", index=False)
    summary = {s: meta.loc[rows[s], "label"].value_counts().to_dict() for s in rows}
    print(json.dumps(summary, indent=1))

    # ---- SVM on Wu features
    svm_train = cap_per_class(rows["train"], y, args.svm_cap, rng)
    need = np.unique(np.concatenate([svm_train, rows["val"], rows["test"]]))
    t1 = time.time()
    feats = Parallel(n_jobs=-1, batch_size=64)(delayed(wafer.wu_features)(maps[i]) for i in need)
    F = dict(zip(need.tolist(), feats))
    print(f"Wu features for {len(need):,} wafers in {time.time() - t1:.0f}s")

    def fmat(idx):
        return np.stack([F[i] for i in idx])

    best = None
    for C in [1, 10, 100]:
        clf = make_pipeline(StandardScaler(), SVC(C=C, gamma="scale", class_weight="balanced", probability=True,
                                                  random_state=args.seed))
        clf.fit(fmat(svm_train), y[svm_train])
        f1 = f1_score(y[rows["val"]], clf.predict_proba(fmat(rows["val"])).argmax(1), average="macro")
        print(f"  SVM C={C}: val macro-F1 {f1:.3f}")
        if best is None or f1 > best[0]:
            best = (f1, C, clf)
    svm = best[2]
    joblib.dump(svm, MODELS / f"svm_seed{args.seed}.joblib")
    svm_pred = svm.predict_proba(fmat(rows["test"])).argmax(1)
    results = {"svm": report("SVM", y[rows["test"]], svm_pred) | {"C": best[1], "n_train": int(len(svm_train))}}

    # ---- CNN
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t2 = time.time()
    X = {s: np.stack(Parallel(n_jobs=-1, batch_size=256)(delayed(wafer.cnn_input)(maps[i]) for i in rows[s]))
         for s in rows}
    print(f"CNN inputs built in {time.time() - t2:.0f}s; training on {device}")
    cnn, log = train_cnn(X["train"], y[rows["train"]], X["val"], y[rows["val"]], device, args.epochs, args.seed)
    torch.save(cnn.state_dict(), MODELS / f"cnn_seed{args.seed}.pt")
    cnn_pred = predict_cnn(cnn, X["test"], device).argmax(1)
    results["cnn"] = report("CNN", y[rows["test"]], cnn_pred) | {"n_train": int(len(rows["train"])), "log": log}

    results["split_counts"] = summary
    results["seed"] = args.seed
    (OUT / f"metrics_seed{args.seed}.json").write_text(json.dumps(results, indent=1))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
