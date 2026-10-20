"""Load the trained baselines behind one interface: proba(list of wafer maps) -> (n, 9) array.

Names accepted by get_classifiers():
  svm, cnn                      the baselines (train_baselines.py)
  cnn_aug_all, cnn_aug_no_occl  CNNs retrained with perturbation augmentation (train_robust.py)
  <name>_cc<k>                  any of the above behind connected-component denoising with
                                minimum cluster size k (wafer.remove_small_clusters)
"""
import re

import joblib
import numpy as np
import torch
from joblib import Parallel, delayed

import wafer
from train_baselines import MODELS, SmallCNN


class SVMClassifier:
    name = "svm"

    def __init__(self, seed=0):
        self.pipe = joblib.load(MODELS / f"svm_seed{seed}.joblib")
        self.cols = self.pipe.classes_

    def proba(self, maps):
        if len(maps) >= 64:
            F = np.stack(Parallel(n_jobs=-1, batch_size=64)(delayed(wafer.wu_features)(m) for m in maps))
        else:
            F = np.stack([wafer.wu_features(m) for m in maps])
        out = np.zeros((len(maps), len(wafer.CLASSES)))
        out[:, self.cols] = self.pipe.predict_proba(F)
        return out


class CNNClassifier:
    def __init__(self, seed=0, device=None, variant="cnn"):
        self.name = variant
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SmallCNN().to(self.device)
        self.model.load_state_dict(torch.load(MODELS / f"{variant}_seed{seed}.pt", map_location=self.device))
        self.model.eval()

    @torch.no_grad()
    def proba(self, maps, batch=512):
        X = np.stack([wafer.cnn_input(m) for m in maps])
        out = [torch.softmax(self.model(torch.from_numpy(X[i:i + batch]).to(self.device)), 1).cpu().numpy()
               for i in range(0, len(X), batch)]
        return np.concatenate(out)


class DenoisedClassifier:
    """Remove small failing-die clusters before handing the map to the base classifier."""

    def __init__(self, base, min_size):
        self.base, self.min_size = base, min_size
        self.name = f"{base.name}_cc{min_size}"

    def proba(self, maps):
        return self.base.proba([wafer.remove_small_clusters(m, self.min_size) for m in maps])


def get_classifier(name, seed=0):
    m = re.fullmatch(r"(.+)_cc(\d+)", name)
    if m:
        return DenoisedClassifier(get_classifier(m.group(1), seed), int(m.group(2)))
    if name == "svm":
        return SVMClassifier(seed)
    return CNNClassifier(seed, variant=name)


def get_classifiers(names, seed=0):
    return [get_classifier(n, seed) for n in names]


def load_all(seed=0):
    return get_classifiers(["svm", "cnn"], seed)
