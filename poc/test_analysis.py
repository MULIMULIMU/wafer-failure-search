"""Tests for the analysis scripts added after the main runs: reconstruction-error signal,
fixed / broken fixtures between repairs, fixture repeatability, target sets, failure feedback.
Run: python -m pytest poc -q"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import pytest

import wafer


def _disc_map(h=40, w=40, fail_share=0.0, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    inside = np.hypot(yy - (h - 1) / 2, xx - (w - 1) / 2) <= min(h, w) / 2
    m = np.where(inside, 1, 0).astype(np.uint8)
    m[inside & (rng.random((h, w)) < fail_share)] = 2
    return m


def test_recon_sectors_remove_every_die():
    rs = pytest.importorskip("recon_signal")
    m = _disc_map(fail_share=0.1)
    x, target, weight = rs.sector_examples(m)
    assert x.shape == target.shape == (rs.N_SECTORS, 2, 64, 64) and weight.shape == (rs.N_SECTORS, 1, 64, 64)
    area = target[0, 0]                      # the wafer-area channel of the full map
    covered = weight.sum(axis=0)[0]          # how often each pixel's dies were removed over the 8 passes
    assert (covered >= area - 1e-4).all()    # every die is removed at least once
    assert (covered <= 2 * area + 1e-4).all()  # dies on a sector boundary are removed twice, never more
    assert covered.sum() < 1.15 * area.sum()
    # the same construction as the pretraining examples
    import pretrain_b3 as pb
    px, pt, pw = pb.masked_example(m, 1.5 * 360 / rs.N_SECTORS, 1 / rs.N_SECTORS)
    assert np.array_equal(x[1], px) and np.array_equal(target[1], pt) and np.array_equal(weight[1], pw)


def test_recon_error_counts_only_the_removed_dies():
    rs = pytest.importorskip("recon_signal")
    target = np.random.default_rng(0).random((3, 8, 2, 64, 64)).astype(np.float32)
    weight = np.zeros((3, 8, 1, 64, 64), np.float32)
    weight[:, :, :, :16] = 1
    pred = target.copy()
    pred[:, :, :, 16:] += 1                  # wrong only where nothing was removed
    assert np.allclose(rs.weighted_error(pred, target, weight), 0)
    pred[1, :, :, :16] += 0.5                # map 1 is off by 0.5 on every removed pixel
    assert rs.weighted_error(pred, target, weight) == pytest.approx([0, 0.25, 0], abs=1e-6)


def test_half_and_half_review_fills_exactly_the_share():
    rs = pytest.importorskip("recon_signal")
    recon = np.arange(100, dtype=float)       # map 99 has the largest reconstruction error
    uncertainty = np.arange(100, dtype=float)[::-1].copy()  # map 0 is the least certain
    mask = rs.half_and_half(recon, uncertainty, 10)
    assert mask.sum() == 10 and mask[95:].all() and mask[:5].all()
    same = rs.half_and_half(recon, recon, 10)  # both signals rank alike: still 10 different maps
    assert same.sum() == 10 and same[90:].all()
    assert rs.top_share(recon, 3).nonzero()[0].tolist() == [97, 98, 99]


def test_model_names_with_seed_and_wrappers():
    import regression
    assert regression.with_seed("cnn", 0) == "cnn"
    assert regression.with_seed("cnn", 2) == "cnn_m2"
    assert regression.with_seed("cnn_aug_all_ew1", 1) == "cnn_aug_all_ew1_m1"
    assert regression.with_seed("cnn_cc2", 1) == "cnn_m1_cc2"          # the wrapper stays last
    assert regression.with_seed("cnn_aug_all_cc2", 0) == "cnn_aug_all_cc2"
    assert regression.with_seed("cnn_aug_all_tta8", 2) == "cnn_aug_all_m2_tta8"


def test_rotation_and_mirror_averaging_is_invariant_to_orientation():
    classifiers = pytest.importorskip("classifiers")
    try:
        clf = classifiers.get_classifier("cnn_tta8")
    except FileNotFoundError as e:
        pytest.skip(f"model weights not available: {e}")
    assert clf.name == "cnn_tta8" and isinstance(clf, classifiers.TTAClassifier)
    maps = [_disc_map(fail_share=0.1, seed=s) for s in range(3)]
    maps[0][5:12, 20:30] = np.where(maps[0][5:12, 20:30] > 0, 2, 0)   # an off-centre cluster
    X = clf.inputs(maps)
    assert len(list(clf.views(X))) == 8
    p = clf.proba(X=X)
    assert p.shape == (3, 9) and np.allclose(p.sum(1), 1)
    turned = np.ascontiguousarray(np.rot90(X, 1, axes=(2, 3))[:, :, ::-1])     # another orientation of the same maps
    assert np.allclose(clf.proba(X=turned), p, atol=1e-5)
    single = clf.base.proba(maps)
    assert not np.allclose(clf.base.logits(X=turned), clf.base.logits(X=X), atol=1e-3)  # the plain CNN is not invariant
    assert np.allclose(np.exp(clf.logits(X=X)), p, atol=1e-6) and single.shape == p.shape
    assert np.allclose(clf.proba(maps), p)                                    # maps or precomputed inputs


def test_fixed_and_broken_fixtures_between_two_models():
    import regression
    types = ["escape", "escape", "misclass", "overkill"]
    before = pd.DataFrame({"fixture_id": range(4), "baseline_failure_type": types, "passed": [False, True, False, True]})
    after = pd.DataFrame({"fixture_id": range(4), "baseline_failure_type": types, "passed": [True, False, False, True]})
    r = regression.fixed_and_broken(before, after)
    assert (r["fixed"], r["broken"], r["pass_before"], r["pass_after"]) == (1, 1, 2, 2)
    assert (r["fixed_escape"], r["broken_escape"], r["broken_overkill"]) == (1, 1, 0)


class FixedClassifier:
    """Always predicts class `pred`."""

    def __init__(self, pred, name="fixed"):
        self.pred, self.name = pred, name

    def proba(self, maps):
        p = np.full((len(maps), 9), 0.01)
        p[:, self.pred] = 0.92
        return p


def _two_fixtures():
    m = _disc_map(fail_share=0.0)
    m[15:25, 15:25] = 2  # a Center-like blob
    fx = pd.DataFrame({"fixture_id": [0, 1], "wafer_id": [5, 6], "true": [0, 0], "true_label": ["Center"] * 2,
                       "baseline_failure_type": ["escape", "escape"], "magnitude": [1.0, 0.4],
                       "occl_mode": ["remove"] * 2, "coarsen": [2, 1], "p_add": [0.0, 0.02], "p_drop": [0.0, 0.0],
                       "occl_center": [0.0, 0.0], "occl_width": [0.0, 0.0], "noise_seed": [0, 0]})
    return fx, [m, m]


def test_replay_changes_only_fixtures_with_a_noise_knob():
    import repeatability as rp
    fx, maps = _two_fixtures()
    a, valid_a = rp.replay(fx, maps, 0)
    b, valid_b = rp.replay(fx, maps, 1)
    assert np.array_equal(a[0], b[0])        # coarsening is deterministic
    assert not np.array_equal(a[1], b[1])    # added noise is redrawn
    assert valid_a.all() and valid_b.all()


def test_second_target_set_does_not_overlap_and_first_is_unchanged():
    import failure_search as fs
    n_classes, none = len(wafer.CLASSES), wafer.CLASS_TO_ID["none"]
    rng = np.random.default_rng(3)
    y = np.repeat(np.arange(n_classes), 40)
    ok = rng.random(len(y)) < 0.8
    # the draw as it was written before target sets existed
    legacy_rng, legacy = np.random.default_rng(0 + 2), []
    for c in range(n_classes):
        pool = np.flatnonzero(ok & (y == c))
        legacy.extend(legacy_rng.choice(pool, size=min(16 if c == none else 8, len(pool)), replace=False))
    first = fs.draw_targets(ok, y, per_class=8, n_none=16, seed=0)
    assert first == sorted(int(i) for i in legacy)
    second = fs.draw_targets(ok, y, per_class=8, n_none=16, seed=0, target_set=2)
    assert not set(first) & set(second) and ok[second].all()
    assert np.bincount(y[second], minlength=n_classes).tolist() == [8] * (n_classes - 1) + [16]
    assert second == fs.draw_targets(ok, y, per_class=8, n_none=16, seed=0, target_set=2)


def test_training_sample_for_mining_is_balanced_and_from_training_rows():
    import mine_failures as mf
    none = wafer.CLASS_TO_ID["none"]
    y = np.array([0] * 50 + [1] * 5 + [none] * 100 + [0] * 20)
    split = pd.DataFrame({"split": ["train"] * 155 + ["test"] * 20, "used": [True] * 150 + [False] * 5 + [True] * 20})
    idx = mf.sample_training_wafers(split, y, per_class=10, n_none=30, seed=0)
    assert (idx < 150).all()                                   # training rows that were used, nothing else
    assert np.bincount(y[idx], minlength=9).tolist() == [10, 5, 0, 0, 0, 0, 0, 0, 30]
    assert np.array_equal(idx, mf.sample_training_wafers(split, y, per_class=10, n_none=30, seed=0))


def test_mining_keeps_valid_failures_with_their_settings():
    import mine_failures as mf
    none = wafer.CLASS_TO_ID["none"]
    m = _disc_map(fail_share=0.0)
    m[15:25, 15:25] = 2
    rows = mf.mine(FixedClassifier(none), [(7, m, 0)], budget=12, occl_mode="remove", rng=np.random.default_rng(0))
    assert rows and all(r["wafer_id"] == 7 and r["failure_type"] == "escape" and r["occl_mode"] == "remove" for r in rows)
    keys = [tuple(round(float(r[k]), 4) for k in mf.SPACE) for r in rows]
    assert len(keys) == len(set(keys))                         # each setting once
    for r in rows:                                             # every kept setting re-creates a valid map
        pert = wafer.apply(m, {**{k: r[k] for k in mf.SPACE}, "occl_mode": "remove"}, seed=0)
        assert wafer.validity(m, pert, label=0)["valid"]


def _feedback_dataset(p_mined, stage_quantiles=()):
    import train_feedback as tf
    from train_robust import AugDataset
    maps = [_disc_map(fail_share=0.05, seed=s) for s in range(6)]
    y = np.array([0, 0, 0, 1, 1, 1])
    mined = pd.DataFrame({"wafer_id": [100, 100, 101, 101], "true": [0, 0, 0, 0], "occl_mode": ["remove"] * 4,
                          "coarsen": [1, 1, 2, 1], "p_add": [0.0, 0.01, 0.0, 0.0], "p_drop": [0.0] * 4,
                          "occl_center": [0.0] * 4, "occl_width": [0.05, 0.0, 0.0, 0.2], "magnitude": [0.25, 0.2, 1.0, 1.0]})
    base = AugDataset(maps, y, (), 0.0)
    return tf.FeedbackDataset(base, mined, {100: maps[0], 101: maps[1]}, p_mined, stage_quantiles)


def test_feedback_replaces_items_only_with_failures_of_the_same_class():
    import torch
    torch.manual_seed(0)
    ds = _feedback_dataset(p_mined=1.0)
    out = [ds[i] for i in range(6)]
    assert [float(o[2]) >= 0 for o in out] == [True, True, True, False, False, False]  # class 1 has no failures
    assert [int(o[1]) for o in out] == [0, 0, 0, 1, 1, 1]
    assert all(o[0].shape == (2, 64, 64) for o in out)
    none_fed = _feedback_dataset(p_mined=0.0)
    assert all(float(none_fed[i][2]) == -1 for i in range(6))


def test_feedback_curriculum_opens_larger_failures_later():
    import torch
    torch.manual_seed(0)
    ds = _feedback_dataset(p_mined=1.0, stage_quantiles=(1 / 3, 2 / 3))
    assert ds.limit[:, 0].tolist() == sorted(ds.limit[:, 0].tolist()) and ds.limit[-1, 0] == 4
    ds.set_epoch(0, 20)
    early = max(float(ds[i][2]) for i in range(3) for _ in range(5))
    assert int(ds.stage) == 0 and early <= 0.25              # only the smallest failures at the start
    ds.set_epoch(19, 20)
    assert int(ds.stage) == 2
    late = set()
    for ep in range(14, 20):
        ds.set_epoch(ep, 20)
        late |= {float(ds[i][2]) for i in range(3)}
    assert max(late) == 1.0                                   # the large ones are in use at the end


def test_fresh_augmentation_draws_a_new_perturbation_each_time():
    import torch
    import train_feedback as tf
    from train_robust import AugDataset
    torch.manual_seed(0)
    m = _disc_map(fail_share=0.1)
    y = np.array([0])
    fixed, fresh = AugDataset([m], y, ("p_add", "p_drop"), 1.0), tf.FreshAugDataset([m], y, ("p_add", "p_drop"), 1.0)
    fixed.tensor_aug = fresh.tensor_aug = lambda x: x          # leave out rotation and flip
    assert torch.equal(fixed[0][0], fixed[0][0])              # the original recipe repeats its draw
    draws = [fresh[0][0] for _ in range(6)]
    assert any(not torch.equal(draws[0], d) for d in draws[1:])
    assert tf.feedback_name("all", 0, True, 0.0, False) == "cnn_aug_all_fr"
    assert tf.feedback_name("all", 2, False, 0.1, True) == "cnn_aug_all_fdc_m2"
    assert tf.feedback_name("all", 1, False, 0.1, False) == "cnn_aug_all_fd_m1"


def test_augmix_fresh_views_and_names():
    import torch
    import train_augmix as ta
    torch.manual_seed(0)
    m = _disc_map(fail_share=0.1)
    y = np.array([0])
    fixed, fresh = ta.AugMixDataset([m], y, ("p_add", "p_drop")), ta.AugMixDataset([m], y, ("p_add", "p_drop"), fresh=True)
    fixed.geo = fresh.geo = lambda x: x                        # leave out rotation and flip
    assert torch.equal(fixed[0][0], fixed[0][0])               # the original recipe repeats its views
    views = [fresh[0][0] for _ in range(4)]
    assert views[0].shape == (3, 2, 64, 64)
    assert all(torch.equal(views[0][0], v[0]) for v in views)  # the clean input stays the same
    assert any(not torch.equal(views[0][1:], v[1:]) for v in views[1:])
    assert ta.augmix_name("all", 0) == "cnn_augmix_all"
    assert ta.augmix_name("no_occl", 2, fresh=True) == "cnn_augmix_no_occl_fr_m2"


def test_results_of_another_split_get_their_own_files():
    from train_robust import run_stem
    assert run_stem("cnn_aug_all_m1", 0) == "cnn_aug_all_m1"   # split 0 keeps the names it always had
    assert run_stem("cnn_aug_all_m1", 1) == "cnn_aug_all_m1_split1"


def test_gains_are_measured_against_the_named_baseline_family():
    import gap
    means = [("cnn", 0.50), ("cnn_aug_all", 0.70), ("resnet18", 0.60), ("resnet18_aug_all", 0.75)]
    fam = pd.DataFrame([{"family": f, "knob": "coarsen", "level": 2.0, "mean": v} for f, v in means])
    levels = [("coarsen", 2.0)]
    assert gap.gain(fam, "cnn_aug_all", levels) == pytest.approx(0.20)                   # the small CNN by default
    assert gap.gain(fam, "resnet18_aug_all", levels, "resnet18") == pytest.approx(0.15)  # each network against its own baseline
    assert np.isnan(gap.gain(fam, "resnet18_aug_no_noise", levels, "resnet18"))          # a family that was not trained


def test_search_tables_read_the_split_in_front_of_the_tag(tmp_path, monkeypatch):
    import compare_search as cs
    monkeypatch.setattr(cs, "SEARCH", tmp_path)
    for split, rate in [(0, 0.6), (1, 0.5)]:
        rows = [{"model": m, "method": "random", **{c: rate for c in cs.METRICS}} for m in ("cnn", "cnn_m1")]
        pd.DataFrame(rows).to_csv(tmp_path / f"summary_seed{split}_r3.csv", index=False)
    t = cs.family_table(["r3", "1:r3"]).set_index("tag")
    assert t.loc["r3", "found_rate_defect_mean"] == pytest.approx(0.6)
    assert t.loc["1:r3", "found_rate_defect_mean"] == pytest.approx(0.5)
    assert t.loc["1:r3", "model_seeds"] == 2


def test_model_choice_counts_items_and_breaks_ties_by_the_search():
    import choose_model as cm

    def rows(family, model, results):
        return [{"family": family, "model": model, "id": i, "level": lv, "result": r} for i, lv, r in results]

    spec = pd.DataFrame(
        rows("a", "a", [("S1", "shall", "PASS"), ("S3a", "shall", "PASS"), ("S3a", "shall", "FAIL")])     # S3a fails as a whole
        + rows("a", "a_m1", [("S1", "shall", "PASS"), ("S3a", "shall", "PASS"), ("S3a", "shall", "PASS")])
        + rows("b", "b", [("S1", "shall", "FAIL"), ("S3a", "shall", "PASS"), ("S3a", "shall", "PASS")])
        + rows("b", "b_m1", [("S1", "shall", "PASS"), ("S3a", "shall", "PASS"), ("S3a", "shall", "PASS")])
        + rows("c", "c", [("S1", "shall", "FAIL"), ("S3a", "shall", "FAIL"), ("S3a", "shall", "PASS")])
        + rows("c", "c_m1", [("S1", "shall", "PASS"), ("S3a", "shall", "PASS"), ("S3a", "shall", "PASS")])
        + rows("method", "method: x", [("S7", "should", "FAIL")]))                                      # not a required item
    t = cm.items_passed(spec).set_index("family")
    assert "method" not in t.index
    assert t.loc["a", "items_passed"] == 3 and t.loc["a", "items_passed_per_seed"] == "1 2"
    assert t.loc["a", "items_failed"] == "S3a:1"
    assert t.loc["c", "items_passed"] == 2 and t.loc["c", "items_failed"] == "S1:1 S3a:1"
    t = t.reset_index()
    t["found_rate_defect"] = t["family"].map({"a": 0.40, "b": 0.35, "c": 0.10})
    assert list(cm.rank(t)["family"]) == ["b", "a", "c"]      # a and b tie on items: the lower found rate wins


def _search_outputs(model, found_by_wafer, true_by_wafer, knobs_by_wafer, clean_wrong=()):
    """Per-wafer rows and failure records of one search run, as failure_search.py writes them."""
    none = wafer.CLASS_TO_ID["none"]
    pw, rec = [], []
    for w, found in found_by_wafer.items():
        pw.append({"model": model, "method": "tpe_shrink", "seed": 0, "wafer_id": w, "found": found, "has_escape": found,
                   "true": true_by_wafer[w], "is_none": true_by_wafer[w] == none, "clean_correct": w not in clean_wrong})
        for magnitude, knobs in knobs_by_wafer.get(w, []):
            rec.append({"model": model, "method": "tpe_shrink", "seed": 0, "wafer_id": w, "failure": True, "magnitude": magnitude,
                        "failure_type": "escape", **{"coarsen": 1, "p_add": 0.0, "p_drop": 0.0, "occl_width": 0.0, **knobs}})
    return pd.DataFrame(pw), pd.DataFrame(rec)


def test_search_by_recipe_names_the_knob_a_model_was_not_trained_on():
    import search_by_recipe as sr
    assert sr.recipe_knob("cnn_aug_no_coarsen") == ("held_out", "resolution")
    assert sr.recipe_knob("cnn_aug_only_occl") == ("trained", "sector")
    assert sr.recipe_knob("cnn_aug_all") == ("", "") and sr.recipe_knob("cnn") == ("", "")
    assert sr.recipe_knob("resnet18_aug_no_occl") == ("held_out", "sector")      # the same for the larger network
    true = {1: 0, 2: 0, 3: 0, 4: wafer.CLASS_TO_ID["none"]}
    # wafer 1: two failures, the smaller one by lower resolution; wafer 2: none found; wafer 3: wrong when clean
    pw, rec = _search_outputs("cnn_aug_no_coarsen_m1", {1: True, 2: False, 3: True, 4: False}, true,
                              {1: [(1.5, {"p_drop": 0.3, "occl_width": 0.1}), (1.0, {"coarsen": 2})],
                               3: [(0.2, {"p_add": 0.01})]}, clean_wrong=(3,))
    t = sr.recipe_table(pw, rec).iloc[0]
    assert t["family"] == "cnn_aug_no_coarsen" and t["targets_defect"] == 2      # wafer 3 is left out
    assert t["found_rate_defect"] == pytest.approx(0.5) and t["found_rate_none"] == 0
    assert t["held_out_share"] == 1.0 and t["smallest_by_resolution"] == 1.0 and np.isnan(t["trained_share"])
    assert t["median_smallest_magnitude"] == 1.0


def test_search_by_class_reports_pooled_and_class_balanced_shares():
    import search_by_recipe as sr
    none = wafer.CLASS_TO_ID["none"]
    true = {1: 0, 2: 0, 3: 0, 4: 1, 5: none}
    pw, _ = _search_outputs("cnn", {1: True, 2: False, 3: False, 4: True, 5: True}, true, {})
    pw["le1_q20"], pw["le1_q40"] = False, pw["wafer_id"] == 4       # only wafer 4 has a failure of magnitude <= 1
    by_class, total = sr.class_tables(pw)
    assert total.iloc[0]["found_rate_defect_magnitude_le1"] == pytest.approx(0.25) and "found_rate_defect_magnitude_le1_q20" not in total
    rates = by_class.set_index("class")["found_rate"]
    assert rates["Center"] == pytest.approx(1 / 3) and rates["Donut"] == 1 and by_class.set_index("class").loc["Center", "wafers"] == 3
    t = total.iloc[0]
    assert t["defect_wafers"] == 4 and t["defect_free_wafers"] == 1
    assert t["found_rate_defect_pooled"] == pytest.approx(0.5)                    # 2 of 4 wafers
    assert t["found_rate_defect_class_balanced"] == pytest.approx((1 / 3 + 1) / 2)  # mean of the two classes
    assert t["found_rate_none"] == 1


def test_search_by_class_can_be_limited_to_the_targets_another_run_shares(tmp_path, monkeypatch):
    import search_by_recipe as sr
    true = {1: 0, 2: 0, 3: 1, 4: 1, 5: wafer.CLASS_TO_ID["none"], 6: 0}
    small, _ = _search_outputs("cnn", {1: True, 2: False, 3: True, 4: True, 5: True}, true, {})
    large, _ = _search_outputs("resnet18", {1: True, 2: True, 3: True, 4: False, 5: False}, true, {})
    other, _ = _search_outputs("resnet18", {2: True, 4: True, 5: True, 6: True}, true, {})  # the same model on another target set
    monkeypatch.setattr(sr, "SEARCH", tmp_path)
    for tag, t in [("small", small), ("large", large), ("other", other)]:
        t.to_csv(tmp_path / f"per_wafer_seed0_{tag}.csv", index=False)
    both = sr.read_runs("per_wafer", ["small", "large"], 0)
    assert len(both) == 10
    _, total = sr.class_tables(sr.shared_targets(both, other))  # wafers 2, 4 and 5 are in both target sets
    t = total.set_index("family")
    assert t.loc["cnn", "defect_wafers"] == 2 and t.loc["resnet18", "defect_wafers"] == 2
    assert t.loc["cnn", "found_rate_defect_pooled"] == pytest.approx(0.5)       # wafer 4, not wafer 2
    assert t.loc["resnet18", "found_rate_defect_pooled"] == pytest.approx(0.5)  # wafer 2, not wafer 4
    assert t.loc["cnn", "found_rate_none"] == 1 and t.loc["resnet18", "found_rate_none"] == 0
    with pytest.raises(SystemExit):  # one model in two runs: its two target sets would be averaged together
        sr.read_runs("per_wafer", ["large", "other"], 0)


def test_search_by_wafer_says_whether_two_families_break_on_the_same_wafers():
    import search_by_recipe as sr
    true = {1: 0, 2: 0, 3: 1, 4: 1, 5: wafer.CLASS_TO_ID["none"]}
    runs = [_search_outputs("cnn", {1: True, 2: True, 3: False, 4: False, 5: True}, true, {})[0],
            _search_outputs("cnn_m1", {1: True, 2: False, 3: False, 4: False, 5: True}, true, {}, clean_wrong=(4,))[0],
            _search_outputs("resnet18", {1: True, 2: True, 3: False, 4: False, 5: False}, true, {})[0],
            _search_outputs("cnn_aug_all", {1: False, 2: False, 3: True, 4: True, 5: False}, true, {})[0]]
    shares = sr.wafer_shares(pd.concat(runs, ignore_index=True))
    s = shares.set_index(["family", "wafer_id"])
    assert s.loc[("cnn", 2), "found_share"] == 0.5 and s.loc[("cnn", 2), "runs"] == 2
    assert s.loc[("cnn", 4), "runs"] == 1  # cnn_m1 gets wafer 4 wrong unperturbed: that run is left out
    t = sr.family_agreement(shares, [("cnn", "resnet18"), ("cnn", "cnn_aug_all")]).set_index("family_b")
    assert t.loc["resnet18", "defect_wafers"] == 4  # the defect-free wafer is not counted
    assert t.loc["resnet18", "found_share_a"] == pytest.approx((1 + 0.5 + 0 + 0) / 4)
    assert t.loc["resnet18", "rank_correlation"] == pytest.approx(0.943, abs=1e-3)      # the same wafers break
    assert t.loc["cnn_aug_all", "rank_correlation"] == pytest.approx(-0.943, abs=1e-3)  # the other wafers break


def test_size_shift_groups_wafers_and_keeps_training_wafers_out_of_the_test():
    import size_shift as ss
    assert list(ss.size_group([439, 599, 600, 999, 1000, 22372])) == ["small", "small", "medium", "medium", "large", "large"]
    assert ss.large_only("cnn_aug_all_ge1000_m1") and ss.large_only("cnn_ge1000") and not ss.large_only("cnn_aug_all_m1")
    assert ss.family("cnn_aug_no_coarsen_ge1000_m2") == "cnn_aug_no_coarsen_ge1000"
    group = np.array(["large", "large", "medium", "medium", "small", "small"])
    in_test = np.array([True, False, True, False, True, False])
    rows = {(g, s): m.tolist() for g, s, m in ss.evaluation_rows(group, in_test, "cnn_ge1000")}
    assert rows[("large", "test lots")] == [True, False, False, False, False, False]  # never the large wafers it trained on
    assert rows[("small", "all lots")] == [False, False, False, False, True, True]
    assert rows[("small", "test lots")] == [False, False, False, False, True, False]
    scopes = {(g, s) for g, s, _ in ss.evaluation_rows(group, in_test, "cnn_aug_all")}  # trained on all sizes: test lots only
    assert scopes == {("large", "test lots"), ("medium", "test lots"), ("small", "test lots")}
    none = wafer.CLASS_TO_ID["none"]
    # class 1 has a single wafer in the second group: left out of macro-F1, still listed
    assert ss.common_classes([np.array([0, 0, 1, 1, none, none]), np.array([0, 0, 1, none, none])], min_wafers=2) == [0, none]
    m = ss.metrics(np.array([0, 0, 1, none, none]), np.array([0, none, 0, none, 0]), [0, none])
    assert m["escape_rate"] == pytest.approx(1 / 3) and m["misclass_rate"] == pytest.approx(1 / 3)
    assert m["overkill_rate"] == pytest.approx(1 / 2) and m["f1_Donut"] == 0
    assert m["f1_Center"] == pytest.approx(0.4) and m["macro_f1"] == pytest.approx((0.4 + 0.5) / 2)


def test_mined_failures_are_loaded_for_one_model_seed_only(tmp_path, monkeypatch):
    import train_feedback as tf
    monkeypatch.setattr(tf, "FEEDBACK", tmp_path)
    for name, wid in [("cnn_aug_all_remove", 1), ("cnn_aug_all_pass", 2), ("cnn_aug_all_m1_remove", 3)]:
        pd.DataFrame({"wafer_id": [wid], "magnitude": [1.0]}).to_csv(tmp_path / f"mined_{name}.csv", index=False)
    assert sorted(tf.load_mined("cnn_aug_all")["wafer_id"]) == [1, 2]      # not the other seed's file
    assert tf.load_mined("cnn_aug_all_m1")["wafer_id"].tolist() == [3]
    with pytest.raises(SystemExit):
        tf.load_mined("cnn_aug_all_m2")


def test_replay_picks_the_smallest_failure_per_wafer():
    import replay_failures as rf
    rec = pd.DataFrame({"model": ["a", "a", "a", "b"], "wafer_id": [5, 5, 6, 5], "failure": [True, True, False, True],
                        "magnitude": [1.5, 0.5, 0.1, 0.2], "true": [0, 0, 0, 0], "failure_type": ["escape"] * 4,
                        "occl_mode": ["remove"] * 4, "coarsen": [1] * 4, "p_add": [0.01] * 4, "p_drop": [0.0] * 4,
                        "occl_center": [0.0] * 4, "occl_width": [0.0] * 4})
    best = rf.smallest_failures(rec, "a")
    assert len(best) == 1 and best["magnitude"].iloc[0] == 0.5
    m = _disc_map(fail_share=0.0)
    m[15:25, 15:25] = 2
    out = rf.replay(best, {5: m}, [FixedClassifier(wafer.CLASS_TO_ID["none"], "bad"), FixedClassifier(0, "good")])
    assert out.set_index("model")["passed"].to_dict() == {"bad": False, "good": True}


def test_repeatability_tables():
    import repeatability as rp
    fx, maps = _two_fixtures()
    none = wafer.CLASS_TO_ID["none"]
    rows = rp.run_replays(fx, maps, [FixedClassifier(none, "ref"), FixedClassifier(0, "good")], range(4))
    assert len(rows) == 2 * 4 * 2
    f = rp.per_fixture(rows, fx, "ref")
    assert f["reproduced"].tolist() == [1.0, 1.0] and f["same_type"].tolist() == [1.0, 1.0]
    assert f["noise_knob"].tolist() == [False, True]
    m = rp.per_model(rows).set_index(["model", "noise_seed"])
    assert m.loc[("good", 2), "passed"] == 2 and m.loc[("ref", 2), "passed"] == 0
