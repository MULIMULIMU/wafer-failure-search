"""Load the trained models behind one interface.

  proba(maps)   -> (n, 9) class probabilities
  decide(maps)  -> (proba, abstain): abstain[i] is True when the map is sent to a person
                   instead of being classified automatically (only gated models abstain)

Names accepted by get_classifier():
  svm, cnn                       the baselines (train_baselines.py)
  cnn_m<k>                       baseline recipe with model seed k (train_robust.py --knobs none)
  cnn_aug_<knobs>[_m<k>]         CNNs retrained with perturbation augmentation (train_robust.py)
  cnn_augmix_<knobs>[_m<k>]      CNNs trained with AugMix-style mixing and a consistency loss (train_augmix.py)
  <name>_cc<k>                   any of the above behind connected-component denoising with
                                 minimum cluster size k (wafer.remove_small_clusters)
  <name>_gate<c>                 any of the above, abstaining when its top probability is below
                                 the threshold that gives c% coverage on clean validation data
                                 (thresholds in results/training/gates.json, from abstain.py)
"""
import json
import re

import joblib
import numpy as np
import torch
from joblib import Parallel, delayed

import wafer
from train_baselines import MODELS, SmallCNN

GATES = wafer.ROOT / "results" / "training" / "gates.json"


class Classifier:
    name = "?"

    def proba(self, maps):
        raise NotImplementedError

    def decide(self, maps):
        return self.proba(maps), np.zeros(len(maps), bool)


class SVMClassifier(Classifier):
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


class CNNClassifier(Classifier):
    def __init__(self, seed=0, device=None, variant="cnn"):
        self.name = variant
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SmallCNN().to(self.device)
        self.model.load_state_dict(torch.load(MODELS / f"{variant}_seed{seed}.pt", map_location=self.device))
        self.model.eval()

    @staticmethod
    def inputs(maps):
        return np.stack([wafer.cnn_input(m) for m in maps])

    @torch.no_grad()
    def logits(self, maps=None, batch=512, mc_dropout=False, X=None):
        """Raw scores. mc_dropout=True keeps the dropout layer active (BatchNorm stays in eval mode).
        X: precomputed inputs (CNNClassifier.inputs), to share preprocessing across models."""
        X = self.inputs(maps) if X is None else X
        for mod in self.model.modules():
            if isinstance(mod, torch.nn.Dropout):
                mod.train(mc_dropout)
        out = [self.model(torch.from_numpy(X[i:i + batch]).to(self.device)).cpu().numpy()
               for i in range(0, len(X), batch)]
        for mod in self.model.modules():
            if isinstance(mod, torch.nn.Dropout):
                mod.eval()
        return np.concatenate(out)

    def proba(self, maps, batch=512):
        z = self.logits(maps, batch)
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)


class DenoisedClassifier(Classifier):
    """Remove small failing-die clusters before handing the map to the base classifier."""

    def __init__(self, base, min_size):
        self.base, self.min_size = base, min_size
        self.name = f"{base.name}_cc{min_size}"

    def proba(self, maps):
        return self.base.proba([wafer.remove_small_clusters(m, self.min_size) for m in maps])

    def logits(self, maps, **kw):
        return self.base.logits([wafer.remove_small_clusters(m, self.min_size) for m in maps], **kw)


class GatedClassifier(Classifier):
    """Send a map to a person when the base model's top probability is below `threshold`."""

    def __init__(self, base, coverage, threshold):
        self.base, self.threshold = base, threshold
        self.name = f"{base.name}_gate{coverage}"

    def proba(self, maps):
        return self.base.proba(maps)

    def decide(self, maps):
        p = self.base.proba(maps)
        return p, p.max(1) < self.threshold


def gate_threshold(name, coverage):
    gates = json.loads(GATES.read_text()) if GATES.exists() else {}
    key = f"{name}@{coverage}"
    if key not in gates:
        raise KeyError(f"no gate threshold for {key}; run abstain.py pick first")
    return gates[key]


def get_classifier(name, seed=0):
    m = re.fullmatch(r"(.+)_gate(\d+)", name)
    if m:
        return GatedClassifier(get_classifier(m.group(1), seed), int(m.group(2)),
                               gate_threshold(m.group(1), int(m.group(2))))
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
