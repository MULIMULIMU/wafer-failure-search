"""Shared code for the proof of concept: data loading, Wu-2015 features, model inputs, perturbations.

Wafer maps use the WM-811K encoding: 0 = outside the wafer, 1 = passing die, 2 = failing die.

The 59 hand-crafted features follow Wu et al. (2015) as implemented in
wafermap_MultiNN/run/preprocess.py (Kang & Kang 2021, MIT license, copy in
reference/). Changes from that code: the input map is not modified in place,
the dominant region is found with np.bincount (scipy.stats.mode changed its
return shape in SciPy 1.11), and regionprops uses the current axis-length names.
"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy import interpolate, ndimage
from skimage import measure
from skimage.transform import radon, resize

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
CLASSES = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Random", "Scratch", "Near-full", "none"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}


# ---------------------------------------------------------------- data

def load_processed():
    """Return (maps, meta): a list of uint8 arrays and the matching metadata table."""
    z = np.load(PROCESSED / "wm811k_labeled.npz")
    flat, shapes, offsets = z["maps_flat"], z["shapes"], z["offsets"]
    maps = [flat[offsets[i]:offsets[i + 1]].reshape(shapes[i]) for i in range(len(shapes))]
    meta = pd.read_csv(PROCESSED / "wm811k_labeled.csv")
    meta["y"] = meta["label"].map(CLASS_TO_ID)
    return maps, meta


def lot_split(meta, seed=0, frac=(0.7, 0.15, 0.15)):
    """Assign each lot to train / val / test so no lot appears in two splits."""
    lots = np.array(sorted(meta["lot"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(lots)
    n_train = int(frac[0] * len(lots))
    n_val = int(frac[1] * len(lots))
    which = {lot: "train" for lot in lots[:n_train]}
    which.update({lot: "val" for lot in lots[n_train:n_train + n_val]})
    which.update({lot: "test" for lot in lots[n_train + n_val:]})
    return meta["lot"].map(which).to_numpy()


# ---------------------------------------------------------------- Wu (2015) features

def _density(x):
    return 100 * np.sum(x == 2) / x.size


def region_density(x):
    rows, cols = x.shape
    r = np.arange(0, rows, rows // 5)
    c = np.arange(0, cols, cols // 5)
    regions = [x[r[0]:r[1], :], x[:, c[4]:], x[r[4]:, :], x[:, c[0]:c[1]]]
    for i in range(1, 4):
        for j in range(1, 4):
            regions.append(x[r[i]:r[i + 1], c[j]:c[j + 1]])
    return np.array([_density(reg) for reg in regions])


def _radon_profile(img, stat):
    theta = np.linspace(0.0, 180.0, max(img.shape), endpoint=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sino = radon(img, theta=theta, preserve_range=True)
    row = stat(sino, axis=1)
    x = np.linspace(1, row.size, row.size)
    return interpolate.interp1d(x, row, kind="cubic")(np.linspace(1, row.size, 20)) / 100


def geometry(img):
    norm_area = img.shape[0] * img.shape[1]
    norm_perim = np.sqrt(img.shape[0] ** 2 + img.shape[1] ** 2)
    labels = measure.label(img, connectivity=1, background=0)
    if labels.max() == 0:
        labels = np.ones_like(labels)
        idx = 0
    else:
        counts = np.bincount(labels.ravel())
        counts[0] = 0
        idx = int(counts.argmax()) - 1
    p = measure.regionprops(labels)[idx]
    return np.array([
        p.area / norm_area,
        p.perimeter / norm_perim,
        p.axis_major_length / norm_perim,
        p.axis_minor_length / norm_perim,
        p.eccentricity,
        p.solidity,
    ])


def wu_features(m):
    """59 features: 13 region densities, 20 Radon means, 20 Radon stds, 6 geometry."""
    fails = np.where(m == 2, 2, 0).astype(np.float64)
    return np.concatenate([
        region_density(m),
        _radon_profile(fails, np.mean),
        _radon_profile(fails, np.std),
        geometry(fails.astype(np.int64)),
    ]).astype(np.float32)


# ---------------------------------------------------------------- CNN input

def cnn_input(m, size=64):
    """Two channels at size x size: wafer area (die present) and failing dies."""
    chans = [(m > 0).astype(np.float32), (m == 2).astype(np.float32)]
    return np.stack([resize(c, (size, size), order=1, anti_aliasing=True, preserve_range=True) for c in chans]).astype(np.float32)


# ---------------------------------------------------------------- perturbations
# Every perturbation keeps the WM-811K encoding (0 / 1 / 2) and the wafer outline,
# so the result is still a plausible wafer map.

def add_noise(m, p_add=0.0, p_drop=0.0, rng=None):
    """Turn passing dies into failures with prob p_add, failing dies into passes with prob p_drop."""
    rng = rng or np.random.default_rng()
    out = m.copy()
    u = rng.random(m.shape)
    out[(m == 1) & (u < p_add)] = 2
    out[(m == 2) & (u < p_drop)] = 1
    return out


def coarsen(m, factor=1, share=0.25):
    """Lower spatial resolution: test results are pooled over factor x factor blocks, then
    mapped back to the original die grid. A block fails if more than `share` of its dies
    failed: lines and clusters survive (thicker), isolated failing dies disappear.
    (A majority vote erased sparse classes such as Scratch and Edge-Loc almost entirely.)"""
    factor = int(factor)
    if factor <= 1:
        return m.copy()
    h, w = m.shape
    H, W = -(-h // factor) * factor, -(-w // factor) * factor
    pad = np.zeros((H, W), dtype=m.dtype)
    pad[:h, :w] = m
    blocks = pad.reshape(H // factor, factor, W // factor, factor)
    n_fail = (blocks == 2).sum(axis=(1, 3))
    n_die = (blocks > 0).sum(axis=(1, 3))
    block_fail = n_fail > share * np.maximum(n_die, 1)
    up = np.repeat(np.repeat(block_fail, factor, axis=0), factor, axis=1)[:h, :w]
    out = np.where(m > 0, 1, 0).astype(m.dtype)
    out[(m > 0) & up] = 2
    return out


def rotate(m, angle=0.0):
    """Rotate the failure pattern about the wafer centre; the wafer outline stays put.
    Dies are often not square (h != w grids), so the rotation is done in physical
    coordinates: grid -> unit disc -> rotate -> grid. Rotating the raw grid instead turns
    the wafer into a different ellipse and pulls edge patterns off the edge."""
    if angle % 360 == 0:
        return m.copy()
    h, w = m.shape
    fails = (m == 2).astype(np.float32)
    t = np.radians(angle)
    rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    scale = np.diag([h / 2, w / 2])
    matrix = scale @ rot.T @ np.linalg.inv(scale)  # output pixel -> input pixel
    centre = np.array([(h - 1) / 2, (w - 1) / 2])
    rot = ndimage.affine_transform(fails, matrix, offset=centre - matrix @ centre, order=0, mode="constant", cval=0.0)
    out = np.where(m > 0, 1, 0).astype(m.dtype)
    out[(m > 0) & (rot > 0.5)] = 2
    return out


OCCLUSION_MODES = ("remove", "pass")


def occlude(m, center_deg=0.0, width=0.0, mode="remove"):
    """Lose test results in an angular sector; width is the sector's share of the full circle.
    mode "remove": the sector is cut out of the map (as if it was never tested), so the wafer
                   outline changes.
    mode "pass":   failing dies in the sector read as passing (a local test escape, e.g. a
                   bad probe-card region); the outline stays intact."""
    if width <= 0:
        return m.copy()
    h, w = m.shape
    yy, xx = np.mgrid[0:h, 0:w]
    ang = np.degrees(np.arctan2(yy - (h - 1) / 2, xx - (w - 1) / 2)) % 360
    sector = np.abs((ang - center_deg + 180) % 360 - 180) <= width * 180
    out = m.copy()
    if mode == "remove":
        out[sector] = 0
    elif mode == "pass":
        out[sector & (m == 2)] = 1
    else:
        raise ValueError(f"unknown occlusion mode {mode!r}")
    return out


def apply(m, params, seed=0):
    """Apply a full perturbation spec in a fixed order. Missing keys mean 'no change'."""
    rng = np.random.default_rng(seed)
    out = rotate(m, params.get("angle", 0.0))
    out = coarsen(out, params.get("coarsen", 1))
    out = add_noise(out, params.get("p_add", 0.0), params.get("p_drop", 0.0), rng)
    out = occlude(out, params.get("occl_center", 0.0), params.get("occl_width", 0.0),
                  params.get("occl_mode", "remove"))
    return out


# Bounds chosen so a person would still give the map its original label.
# v3.1 (after the 40-item blind check on 2026-10-17): coarsen capped at 2, since all five
# coarsen-3 failures were judged "label changed" or "unsure".
BOUNDS = {"p_add": 0.05, "p_drop": 0.3, "coarsen": 2, "occl_width": 0.2}


def magnitude(params):
    """Perturbation size in [0, 4]: each bounded knob contributes value / bound.
    Rotation is free because no WM-811K class depends on orientation."""
    return (params.get("p_add", 0.0) / BOUNDS["p_add"]
            + params.get("p_drop", 0.0) / BOUNDS["p_drop"]
            + (params.get("coarsen", 1) - 1) / (BOUNDS["coarsen"] - 1)
            + params.get("occl_width", 0.0) / BOUNDS["occl_width"])


def pattern_dies(m):
    """Failing dies that touch another failing die (8-neighbourhood). Isolated failures are
    background noise in most classes, so they are left out of the retention check, unless
    every failure is isolated (as in sparse Random maps)."""
    fails = m == 2
    neighbours = ndimage.convolve(fails.astype(np.int16), np.ones((3, 3), np.int16), mode="constant") - fails
    pattern = fails & (neighbours > 0)
    return pattern if pattern.any() else fails


def fail_retention(m, pert, angle=0.0):
    """Share of the original pattern dies still failing after perturbation. The original is
    rotated by the same angle first, since rotation moves the pattern without removing it."""
    ref = pattern_dies(rotate(m, angle))
    n = ref.sum()
    return 1.0 if n == 0 else float((ref & (pert == 2)).sum() / n)


def fail_growth(m, pert, angle=0.0):
    """Failing dies added by the perturbation, as a share of the original die count."""
    ref = rotate(m, angle)
    return float(((pert == 2).sum() - (ref == 2).sum()) / max((ref > 0).sum(), 1))


# A perturbed map only counts if a person would still give it the original label.
# v3: the growth limit was added after the PoC, where coarsening a dense Random map turned it
# almost entirely red and the classifier's "Near-full" answer was arguably correct.
# v3.1: the limit is symmetric. In the blind check all 12 Near-full "failures" came from
# missed failures that lowered the failing share by 16-33 points, into the Random range,
# and were judged "label changed" or "unsure".
MIN_RETENTION = 0.5     # keep at least half of the original pattern dies failing
MAX_FAIL_GROWTH = 0.10  # change the failing-die share by at most 10 percentage points
MAX_FAIL_CHANGE = MAX_FAIL_GROWTH


# v4: a 'none' (defect-free) target may not become denser than defect-free wafers normally are.
# 20% is the 95th percentile of the failing share among 'none' wafers (median 9.8%); the
# Random class starts around 29% (5th percentile).
NONE_MAX_FAIL_SHARE = 0.20
# v4 (R2.5 blind check, 2026-10-21): all four 'none' failures judged "no longer defect-free"
# came from coarsening, which merges scattered failing dies into blocks that read as a local
# cluster. 15 dies is the 95th percentile of the largest failing cluster on defect-free
# training wafers; it rejects 3 of those 4 and none of the 4 judged still defect-free.
NONE_MAX_CLUSTER = 15


def largest_cluster(m):
    """Size (in dies) of the largest 8-connected group of failing dies."""
    labels, n = ndimage.label(m == 2, structure=np.ones((3, 3), int))
    return int(np.bincount(labels.ravel())[1:].max()) if n else 0


def validity(m, pert, angle=0.0, label=None):
    """Is the perturbed map still a fair test of the original label? `invalid_by` names the
    first rule that rejects it, so the report can say which rule does the work."""
    ret = fail_retention(m, pert, angle)
    growth = fail_growth(m, pert, angle)
    share = float((pert == 2).sum() / max((m > 0).sum(), 1))
    is_none = label in ("none", CLASS_TO_ID["none"])
    reasons = []
    if ret < MIN_RETENTION and not is_none:  # a defect-free map has no pattern to lose
        reasons.append("retention")
    if abs(growth) > MAX_FAIL_CHANGE:
        reasons.append("fail_change")
    if is_none and share > NONE_MAX_FAIL_SHARE:
        reasons.append("none_cap")
    if is_none and largest_cluster(pert) > NONE_MAX_CLUSTER:
        reasons.append("none_cluster")
    return {"retention": ret, "growth": growth, "fail_share": share,
            "valid": not reasons, "invalid_by": "+".join(reasons)}


def remove_small_clusters(m, min_size=2):
    """Connected-component denoising: failing-die clusters (8-connected) smaller than min_size
    read as passing. Unlike a median filter, a thin scratch survives because its dies touch."""
    if min_size <= 1:
        return m.copy()
    fails = m == 2
    labels, n = ndimage.label(fails, structure=np.ones((3, 3), int))
    if n == 0:
        return m.copy()
    sizes = np.bincount(labels.ravel())
    small = (sizes < min_size)[labels] & fails
    out = m.copy()
    out[small] = 1
    return out
