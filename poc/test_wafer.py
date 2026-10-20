"""Sanity checks for features and perturbations. Run: python -m pytest poc -q"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pytest

import wafer


@pytest.fixture(scope="module")
def sample_maps():
    maps, meta = wafer.load_processed()
    rng = np.random.default_rng(0)
    picks = []
    for c in wafer.CLASSES:
        pool = np.flatnonzero((meta["label"] == c) & (meta["die_size"] > 100))
        picks.extend(rng.choice(pool, size=3, replace=False))
    return [maps[i] for i in picks]


def test_identity(sample_maps):
    for m in sample_maps:
        assert np.array_equal(wafer.apply(m, {}), m)
        assert wafer.fail_retention(m, m) == 1.0


@pytest.mark.parametrize("params", [
    {"angle": 73}, {"coarsen": 3}, {"p_add": 0.05}, {"p_drop": 0.3},
    {"angle": 200, "coarsen": 2, "p_add": 0.02, "p_drop": 0.1},
])
def test_outline_and_encoding_kept(sample_maps, params):
    for m in sample_maps:
        out = wafer.apply(m, params, seed=1)
        assert out.shape == m.shape
        assert set(np.unique(out)) <= {0, 1, 2}
        assert np.array_equal(out > 0, m > 0)


def test_rotation_keeps_pattern_on_non_square_grid():
    # Edge-Ring on a 30 x 50 grid: the ring must stay on the wafer edge after rotating 90 degrees.
    h, w = 30, 50
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot((yy - (h - 1) / 2) / (h / 2), (xx - (w - 1) / 2) / (w / 2))
    m = np.where(r <= 1, 1, 0).astype(np.uint8)
    m[(r > 0.85) & (r <= 1)] = 2
    out = wafer.rotate(m, 90)
    assert wafer.fail_retention(m, out, 90) > 0.8
    assert r[out == 2].min() > 0.75


def test_occlusion_only_removes(sample_maps):
    for m in sample_maps:
        out = wafer.occlude(m, center_deg=120, width=0.2)
        assert np.all((out == m) | (out == 0))
        share = (out == 0).sum() - (m == 0).sum()
        assert 0 < share <= 0.3 * (m > 0).sum()


def test_occlusion_pass_mode_keeps_outline(sample_maps):
    for m in sample_maps:
        out = wafer.occlude(m, center_deg=120, width=0.2, mode="pass")
        assert np.array_equal(out > 0, m > 0)
        changed = out != m
        assert np.all(m[changed] == 2) and np.all(out[changed] == 1)


def test_growth_limit_rejects_inflated_maps():
    # a dense random-like map: coarsening turns most of it red, which must be invalid
    rng = np.random.default_rng(0)
    h = w = 40
    yy, xx = np.mgrid[0:h, 0:w]
    inside = np.hypot(yy - 19.5, xx - 19.5) <= 20
    m = np.where(inside, 1, 0).astype(np.uint8)
    m[inside & (rng.random((h, w)) < 0.45)] = 2
    assert not wafer.validity(m, wafer.coarsen(m, 2))["valid"]
    # light noise on the same map stays valid
    assert wafer.validity(m, wafer.add_noise(m, p_add=0.05, rng=rng))["valid"]


def test_fail_share_limit_is_symmetric():
    # a near-full map: dropping 30% of its failures pulls it into the Random range -> invalid
    rng = np.random.default_rng(1)
    h = w = 40
    yy, xx = np.mgrid[0:h, 0:w]
    inside = np.hypot(yy - 19.5, xx - 19.5) <= 20
    m = np.where(inside, 1, 0).astype(np.uint8)
    m[inside & (rng.random((h, w)) < 0.88)] = 2
    v = wafer.validity(m, wafer.add_noise(m, p_drop=0.3, rng=rng))
    assert v["growth"] < -wafer.MAX_FAIL_CHANGE and not v["valid"]


def test_remove_small_clusters_keeps_thin_lines():
    m = np.ones((20, 20), np.uint8)
    for i in range(3, 15):          # a one-die-wide diagonal scratch
        m[i, i] = 2
    m[2, 17] = 2                    # an isolated failing die
    out = wafer.remove_small_clusters(m, min_size=2)
    assert out[2, 17] == 1
    assert all(out[i, i] == 2 for i in range(3, 15))
    assert np.array_equal(out > 0, m > 0)


def test_grid_respects_coarsen_bound():
    import failure_search
    assert max(p["coarsen"] for p in failure_search.GRID) == wafer.BOUNDS["coarsen"]


class FakeProblem:
    """Stands in for failure_search.Problem: fails whenever p_drop >= 0.1."""

    def __init__(self, budget):
        self.budget, self.records = budget, []

    @property
    def remaining(self):
        return self.budget - len(self.records)

    def evaluate(self, params_list, source="search"):
        import failure_search
        new = []
        for p in [failure_search.clip_params(p) for p in params_list][: self.remaining]:
            fail = p["p_drop"] >= 0.1
            rec = dict(p, magnitude=wafer.magnitude(p), failure=fail, valid=True,
                       margin=-0.5 if fail else 0.5, source=source)
            self.records.append(rec)
            new.append(rec)
        return new


def test_greedy_shrink_drops_unneeded_knobs():
    import failure_search
    base = {"coarsen": 3, "p_add": 0.04, "p_drop": 0.3, "occl_center": 10, "occl_width": 0.2}
    prob = FakeProblem(budget=40)
    best, used = failure_search.greedy_shrink(prob, base, max_queries=40)
    assert best["coarsen"] == 1 and best["p_add"] == 0 and best["occl_width"] == 0
    assert 0.1 <= best["p_drop"] <= 0.3
    assert used == len(prob.records) <= 40
    assert all(r["source"] == "shrink" for r in prob.records)


def test_greedy_shrink_respects_budget():
    import failure_search
    base = {"coarsen": 3, "p_add": 0.04, "p_drop": 0.3, "occl_center": 10, "occl_width": 0.2}
    prob = FakeProblem(budget=5)
    _, used = failure_search.greedy_shrink(prob, base, max_queries=12)
    assert used == 5 and prob.remaining == 0


@pytest.mark.parametrize("name", ["grid", "random", "tpe", "tpe_shrink"])
def test_every_method_spends_the_whole_budget(name):
    import failure_search
    prob = FakeProblem(budget=40)
    failure_search.METHODS[name](prob, np.random.default_rng(0))
    assert len(prob.records) == 40


def test_agent_reply_parsing():
    agent = pytest.importorskip("agent")
    act, cands = agent.parse('{"reasoning": "x", "action": "propose", "candidates": [[2, 0.01, 0.1, 90, 0.05]]}', 10)
    assert act == "propose" and cands[0]["coarsen"] == 2 and cands[0]["occl_center"] == 90
    act, (base, n) = agent.parse('noise {"action": "shrink", "base": [3, 0.9, 0.3, 0, 0.2], "max_queries": 50}', 10)
    assert act == "shrink" and n == agent.MAX_SHRINK_QUERIES and base["p_add"] == wafer.BOUNDS["p_add"]
    assert agent.parse("not json", 10) == ("propose", [])


def test_noise_rates(sample_maps):
    m = max(sample_maps, key=lambda x: (x == 1).sum())
    out = wafer.add_noise(m, p_add=0.05, rng=np.random.default_rng(0))
    added = ((m == 1) & (out == 2)).sum() / (m == 1).sum()
    assert 0.03 < added < 0.07


def test_magnitude_range():
    assert wafer.magnitude({}) == 0
    top = {"p_add": wafer.BOUNDS["p_add"], "p_drop": wafer.BOUNDS["p_drop"],
           "coarsen": wafer.BOUNDS["coarsen"], "occl_width": wafer.BOUNDS["occl_width"], "angle": 123}
    assert wafer.magnitude(top) == pytest.approx(4.0)


def test_wu_features_shape(sample_maps):
    for m in sample_maps:
        f = wafer.wu_features(m)
        assert f.shape == (59,) and np.all(np.isfinite(f))


def test_cnn_input(sample_maps):
    x = wafer.cnn_input(sample_maps[0])
    assert x.shape == (2, 64, 64) and x.min() >= 0 and x.max() <= 1
