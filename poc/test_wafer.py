"""Sanity checks for features and perturbations. Run: python -m pytest poc -q"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pytest

import wafer


@pytest.fixture(scope="module")
def sample_maps():
    if not (wafer.PROCESSED / "wm811k_labeled.npz").exists():
        pytest.skip("processed WM-811K data not available (run poc/prepare_data.py)")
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
    act, cands, err = agent.parse('{"reasoning": "x", "action": "propose", "candidates": [[2, 0.01, 0.1, 90, 0.05]]}', 10)
    assert act == "propose" and not err and cands[0]["coarsen"] == 2 and cands[0]["occl_center"] == 90
    act, (base, n), err = agent.parse('noise {"action": "shrink", "base": [3, 0.9, 0.3, 0, 0.2], "max_queries": 50}', 10)
    assert act == "shrink" and n == agent.MAX_SHRINK_QUERIES and base["p_add"] == wafer.BOUNDS["p_add"]
    assert agent.parse("not json", 10)[2] == "no JSON object found"
    assert "no usable candidates" in agent.parse('{"candidates": [[1, 2]]}', 10)[2]


class ScriptedLLM:
    """Stands in for the language model: replies from a fixed list, then repeats the last one."""

    def __init__(self, replies):
        self.replies, self.calls = list(replies), 0

    def chat(self, system, user, **kw):
        self.calls += 1
        return (self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]), 10, 5


def test_agent_retries_once_then_pads():
    agent = pytest.importorskip("agent")
    good = '{"reasoning": "x", "candidates": [[1, 0.01, 0.2, 0, 0], [2, 0, 0, 0, 0]]}'
    llm = ScriptedLLM(["oops", good])
    a = agent.AgentSearcher(llm, version="v2", batch=2)
    prob = FakeProblem(budget=2)
    prob.m, prob.y, prob.occl_mode = _disc_map(fail_share=0.1), 0, "remove"
    stats = a(prob, np.random.default_rng(0))
    assert stats["retries"] == 1 and stats["parse_failures"] == 0 and len(prob.records) == 2
    assert a.steps[0]["retried"] and a.steps[0]["parse_ok"]


def test_hybrid_hands_agent_points_to_tpe_without_requerying():
    agent = pytest.importorskip("agent")
    reply = '{"reasoning": "x", "candidates": ' + str([[1, 0.01 * i % 0.05, 0.03 * i, 10 * i, 0] for i in range(10)]) + "}"
    h = agent.HybridSearcher(agent.AgentSearcher(ScriptedLLM([reply]), version="v2"), n_agent=10)
    prob = FakeProblem(budget=40)
    prob.m, prob.y, prob.occl_mode = _disc_map(fail_share=0.1), 0, "remove"
    stats = h(prob, np.random.default_rng(0))
    assert len(prob.records) == 40 and stats["tpe_queries"] == 30
    assert [r["source"] for r in prob.records[:10]] == ["agent"] * 10


def test_probe_settings_are_single_knobs_at_max():
    agent = pytest.importorskip("agent")
    probes = agent.probe_settings(_disc_map(fail_share=0.1))
    assert len(probes) == 4
    assert [wafer.magnitude(p) for p in probes] == pytest.approx([1.0, 1.0, 1.0, 1.0])


def _disc_map(h=40, w=40, fail_share=0.0, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    inside = np.hypot(yy - (h - 1) / 2, xx - (w - 1) / 2) <= min(h, w) / 2
    m = np.where(inside, 1, 0).astype(np.uint8)
    m[inside & (rng.random((h, w)) < fail_share)] = 2
    return m


def test_none_target_rules():
    m = _disc_map(fail_share=0.18, seed=3)  # a dense but still defect-free-looking map
    noisy = wafer.add_noise(m, p_add=0.05, rng=np.random.default_rng(0))
    v = wafer.validity(m, noisy, label="none")
    assert not v["valid"] and "none_cap" in v["invalid_by"]
    assert wafer.validity(m, noisy, label=0)["valid"]  # the cap applies to 'none' targets only
    # removing failures from a defect-free map is fine: there is no pattern to keep
    thin = wafer.add_noise(m, p_drop=0.3, rng=np.random.default_rng(0))
    assert "retention" not in wafer.validity(m, thin, label="none")["invalid_by"]


def test_none_target_cluster_rule():
    m = _disc_map(fail_share=0.0)
    for y, x in [(10, 10), (12, 25), (25, 12), (28, 28), (20, 33), (33, 20)]:  # scattered single failures
        m[y, x] = 2
    assert wafer.largest_cluster(m) == 1 and wafer.validity(m, m, label="none")["valid"]
    blob = m.copy()
    blob[14:19, 14:19] = 2  # a 25-die cluster: reads as a local defect
    v = wafer.validity(m, blob, label="none")
    assert wafer.largest_cluster(blob) == 25 and "none_cluster" in v["invalid_by"]
    assert "none_cluster" not in wafer.validity(m, blob, label=0)["invalid_by"]  # defect targets unaffected


def test_failure_types():
    import failure_search as fs
    none = wafer.CLASS_TO_ID["none"]
    assert fs.failure_type(0, none) == "escape"
    assert fs.failure_type(0, 3) == "misclass"
    assert fs.failure_type(none, 2) == "overkill"
    assert fs.failure_type(4, 4) == ""


class FixedClassifier:
    """Always predicts class `pred`; abstains when told to."""
    name = "fixed"

    def __init__(self, pred, abstain=False):
        self.pred, self.abstain = pred, abstain

    def proba(self, maps):
        p = np.full((len(maps), 9), 0.01)
        p[:, self.pred] = 0.92
        return p

    def decide(self, maps):
        return self.proba(maps), np.full(len(maps), self.abstain)


def test_problem_marks_failures_and_abstentions():
    import failure_search as fs
    m = _disc_map(fail_share=0.0)
    m[15:25, 15:25] = 2  # a Center-like blob
    center = wafer.CLASS_TO_ID["Center"]
    none = wafer.CLASS_TO_ID["none"]
    small = {"p_add": 0.01}
    prob = fs.Problem(m, center, FixedClassifier(none), budget=3)
    assert not prob.clean_correct
    rec = prob.evaluate([small])[0]
    assert rec["failure"] and rec["failure_type"] == "escape"
    gated = fs.Problem(m, center, FixedClassifier(none, abstain=True), budget=3)
    rec = gated.evaluate([small])[0]
    assert rec["abstained"] and not rec["failure"]


def test_summary_reports_absolute_counts():
    import pandas as pd
    import failure_search as fs
    none = wafer.CLASS_TO_ID["none"]
    rows = []
    for wid, true, ftype, mag in [(1, 0, "escape", 0.4), (2, 0, "misclass", 1.5), (3, none, "overkill", 0.8), (4, 0, "", 0)]:
        for q in range(4):
            hit = bool(ftype) and q == 2
            rows.append({"model": "m", "method": "x", "seed": 0, "wafer_id": wid, "true": true, "query": q,
                         "valid": True, "failure": hit, "failure_type": ftype if hit else "", "magnitude": mag,
                         "pred": none if ftype == "escape" else 3, "abstained": False, "source": "search"})
    df = pd.DataFrame(rows)
    _, s = fs.summarize(df, budget=4)
    r = s.iloc[0]
    assert (r["wafers_with_escape"], r["wafers_with_misclass"], r["wafers_with_overkill"]) == (1, 1, 1)
    assert r["targets_defect"] == 3 and r["targets_none"] == 1
    assert r["found_rate_defect"] == pytest.approx(2 / 3)
    assert r["share_escape"] == pytest.approx(1 / 3)


def test_gate_threshold_gives_requested_coverage():
    import abstain
    conf = np.linspace(0.3, 1.0, 1001)
    t = abstain.thresholds_for(conf, [90])[90]
    assert (conf >= t).mean() == pytest.approx(0.90, abs=0.002)
    proba = np.array([[0.9, 0.1], [0.4, 0.6], [0.55, 0.45]])
    proba = np.pad(proba, ((0, 0), (0, 7)))  # pad to 9 classes; top probabilities 0.9, 0.6, 0.55
    st = abstain.gate_stats(proba, np.array([0, 0, 0]), threshold=0.58)
    assert st["coverage"] == pytest.approx(2 / 3)
    assert st["error_auto"] == pytest.approx(1 / 2)  # of the two automatic maps, row 2 is wrong


def test_run_config_records_code_version(tmp_path):
    import argparse
    import json
    from runlog import RunConfig
    rc = RunConfig(tmp_path / "rc.json", argparse.Namespace(a=1))
    cfg = json.loads(rc.save(extra="x") and (tmp_path / "rc.json").read_text())
    assert cfg["args"] == {"a": 1} and "commit" in cfg["git"] and "torch" in cfg["libraries"]


def test_regression_evaluate_counts_outcomes():
    import pandas as pd
    import regression
    none = wafer.CLASS_TO_ID["none"]
    m = _disc_map(fail_share=0.05)
    fx = pd.DataFrame({"fixture_id": [0, 1, 2], "wafer_id": [10, 11, 12], "true": [0, 0, none],
                       "true_label": ["Center", "Center", "none"], "baseline_pred": [none, 3, 0],
                       "baseline_failure_type": ["escape", "misclass", "overkill"], "magnitude": [0.5] * 3,
                       "occl_mode": ["remove"] * 3, "coarsen": [1] * 3, "p_add": [0.01] * 3, "p_drop": [0.0] * 3,
                       "occl_center": [0.0] * 3, "occl_width": [0.0] * 3, "noise_seed": [0] * 3})
    clean = pd.DataFrame({"wafer_id": [1, 2], "true": [none, none]})
    out, totals = regression.evaluate(FixedClassifier(none), fx, [m] * 3, clean, [m] * 2)
    assert out["failure_type"].tolist() == ["escape", "escape", ""]
    assert (totals["escapes"], totals["passed"], totals["clean_accuracy"]) == (2, 1, 1.0)
    accepted = out.assign(passed=[True, False, True])
    assert regression.regressions(out, accepted)["fixture_id"].tolist() == [0]


def test_escape_penalty_only_counts_defect_wafers():
    import torch
    import train_robust
    none = wafer.CLASS_TO_ID["none"]
    logits = torch.zeros(3, 9)
    logits[0, none] = 5.0   # defect wafer, model leans to 'none' -> penalised
    logits[1, 0] = 5.0      # defect wafer, model is right -> small penalty
    logits[2, none] = 5.0   # defect-free wafer -> ignored
    y = torch.tensor([0, 0, none])
    p = torch.softmax(logits, 1)[:2, none].mean()
    assert float(train_robust.escape_penalty(logits, y)) == pytest.approx(float(p))
    assert float(train_robust.escape_penalty(logits[2:], y[2:])) == 0.0
    assert train_robust.model_name("all", 2, 1.0) == "cnn_aug_all_ew1_m2"


def test_agent_log_failure_modes(tmp_path):
    import json
    agent_logs = pytest.importorskip("agent_logs")
    rows = []
    for step, (improved, tool, on_fail) in enumerate([(False, "", None), (False, "", None), (False, "shrink", False),
                                                       (True, "shrink", True), (False, "", None)]):
        rows.append({"method": "agent_v3", "seed": 0, "wafer_id": 7, "step": step, "improved": improved,
                     "queries": 10, "valid": 8, "duplicates": 1, "tool": tool, "tool_on_failure": on_fail,
                     "parse_ok": step != 1, "retried": step == 1, "tokens_in": 100, "tokens_out": 20, "seconds": 1.0})
    path = tmp_path / "agent_steps_seed0_t_agent_v3.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    t = agent_logs.connect(files=[path]).sql(agent_logs.FAILURE_MODES).df().iloc[0]
    assert (t["decisions"], t["stalls"], t["tool_misuse"], t["tool_calls"], t["format_errors"]) == (5, 1, 1, 2, 1)
    assert t["invalid_share"] == pytest.approx(0.2)


def test_review_sets_fill_exactly_the_share():
    import operating_points as op
    u = np.linspace(0, 1, 100)          # map 99 is the most uncertain
    disagree = np.zeros(100, bool)
    disagree[[0, 1, 2]] = True          # three confident maps the SVM disagrees with
    combined, gate, rand, ok = op.review_sets(u, disagree, 0.10, rng=np.random.default_rng(0))
    assert ok and combined.sum() == gate.sum() == rand.sum() == 10
    assert combined[[0, 1, 2]].all() and combined[93:].all() and not combined[92]
    assert gate[90:].all() and not gate[:90].any()
    many = np.zeros(100, bool)
    many[:15] = True                    # disagreement alone above the share -> infeasible
    assert not op.review_sets(u, many, 0.10)[3]


def test_mutual_information_is_zero_when_members_agree():
    import operating_points as op
    p = np.tile(np.array([[0.7, 0.3], [0.2, 0.8]]), (3, 1, 1))
    assert np.allclose(op._mutual_information(p), 0)
    q = np.array([[[1.0, 0.0]], [[0.0, 1.0]]])  # two members, opposite and certain
    assert op._mutual_information(q)[0] == pytest.approx(np.log(2))


def test_tagged_cache_adds_models_on_the_same_wafers(tmp_path, monkeypatch):
    import operating_points as op
    monkeypatch.setattr(op, "OUT", tmp_path)
    y = np.array([0, 8, 8])
    np.savez(tmp_path / "cache_test.npz", y=y, **{"cnn|p_add|0|logits": np.zeros((3, 9))})
    np.savez(tmp_path / "cache_test_augmix.npz", y=y, **{"cnn_augmix_all|p_add|0|logits": np.ones((3, 9))})
    np.savez(tmp_path / "cache_val.npz", y=y[:2], **{"cnn|p_add|0|logits": np.zeros((2, 9))})
    assert op.models_in(op.load("test")) == ["cnn", "cnn_augmix_all"]
    assert op.models_in(op.load("val")) == ["cnn"]
    np.savez(tmp_path / "cache_test_other.npz", y=y[::-1], **{"x|p_add|0|logits": np.ones((3, 9))})
    with pytest.raises(ValueError):
        op.load("test")


def test_unlabeled_pretraining_skips_lots_outside_training():
    import pandas as pd
    import prepare_unlabeled as pu
    split = pd.DataFrame({"lot": ["a", "a", "b", "c", "d"], "split": ["train", "val", "train", "test", "excluded"]})
    assert pu.held_out_lots(split) == {"a", "c", "d"}  # one val wafer is enough to drop lot a
    ok = pu.size_ok(np.array([101, 100, 500]), np.array([10, 30, 9]), np.array([10, 30, 30]))
    assert ok.tolist() == [True, False, False]


def test_b3_masking_weights_only_the_removed_dies():
    import pretrain_b3 as pb
    m = _disc_map(fail_share=0.1)
    x, target, weight = pb.masked_example(m, center_deg=90, width=0.2)
    assert x.shape == target.shape == (2, 64, 64) and weight.shape == (1, 64, 64)
    assert weight.sum() > 0
    covered = weight[0] > 0.5
    assert (x[0][covered] < target[0][covered]).all()  # the wafer area is gone where the loss counts
    assert np.allclose(x[:, weight[0] == 0], target[:, weight[0] == 0], atol=0.05)
    assert pb.masked_example(m, 90, 0.0)[2].sum() == 0  # nothing removed, nothing to learn


def test_b3_model_shapes_loss_and_encoder_transfer():
    import torch
    import pretrain_b3 as pb
    from train_baselines import SmallCNN
    model = pb.MaskedRecon()
    with torch.no_grad():
        out = model(torch.zeros(2, 2, 64, 64))
    assert out.shape == (2, 2, 64, 64) and 0 <= float(out.min()) and float(out.max()) <= 1
    target, weight = torch.rand(2, 2, 64, 64), torch.zeros(2, 1, 64, 64)
    weight[:, :, :8] = 1
    pred = target.clone()
    pred[:, :, 8:] += 1  # wrong only where the weight is zero
    assert float(pb.masked_mse(pred, target, weight)) == pytest.approx(0)
    SmallCNN().features.load_state_dict(model.encoder.state_dict())  # strict: same layers


def test_b3_fine_tuning_starts_from_the_pretrained_encoder(tmp_path):
    import torch
    import pretrain_b3 as pb
    import train_robust as tr
    from train_baselines import SmallCNN
    pre = pb.MaskedRecon()
    torch.save(pre.state_dict(), tmp_path / "b3.pt")
    model = SmallCNN()
    tr.load_encoder(model, tmp_path / "b3.pt")
    for a, b in zip(model.features.state_dict().values(), pre.encoder.state_dict().values()):
        assert torch.equal(a, b)
    assert tr.model_name("none", 0, pretrained=True) == "cnn_b3"
    assert tr.model_name("no_occl", 2, pretrained=True) == "cnn_b3_aug_no_occl_m2"
    assert tr.model_name("all", 1) == "cnn_aug_all_m1"  # names without --init unchanged


def test_the_start_of_a_model_name_says_which_network_it_is():
    import torch
    import train_baselines as tb
    import train_robust as tr
    assert isinstance(tb.network("cnn_aug_all_m1"), tb.SmallCNN) and isinstance(tb.network("cnn_b3"), tb.SmallCNN)
    net = tb.network("resnet18_aug_no_occl_m2")
    assert isinstance(net, tb.ResNet18)
    assert sum(p.numel() for p in net.parameters()) == 11_172_873  # the ResNet-18 layout with a 2-channel 3x3 stem
    with torch.no_grad():
        x = torch.zeros(2, 2, 64, 64)
        assert net.eval().features(x).shape == (2, 512, 8, 8)  # no downsampling in the stem, three stages halve the map
        assert net(x).shape == (2, 9)
    with pytest.raises(ValueError):
        tb.network("vgg_aug_all")
    assert tr.model_name("none", 0, arch="resnet18") == "resnet18"
    assert tr.model_name("no_coarsen", 2, arch="resnet18") == "resnet18_aug_no_coarsen_m2"
    assert tr.model_name("all", 1) == "cnn_aug_all_m1"  # the small CNN keeps its names


def test_training_can_be_limited_to_wafers_with_many_dies():
    import pandas as pd
    import train_baselines as tb
    import train_robust as tr
    split = pd.DataFrame({"split": ["train", "train", "val", "test", "test"], "used": [True, True, True, True, False]})
    n_die = [500, 1200, 1500, 2000, 3000]
    assert {s: r.tolist() for s, r in tr.split_rows(split, n_die).items()} == {"train": [0, 1], "val": [2], "test": [3]}
    assert tr.split_rows(split, n_die, min_dies=1000)["train"].tolist() == [1]  # the wafer with 500 dies is left out
    assert tr.model_name("none", 0, min_dies=1000) == "cnn_ge1000"
    assert tr.model_name("all", 1, min_dies=1000) == "cnn_aug_all_ge1000_m1"
    assert isinstance(tb.network("cnn_aug_all_ge1000_m1"), tb.SmallCNN)


def test_raw_unpickler_refuses_unlisted_globals():
    import io
    import pickle
    import prepare_data
    data = pickle.dumps(io.StringIO("x"), protocol=2)  # any global outside the scanned list
    with pytest.raises(pickle.UnpicklingError):
        prepare_data.RawUnpickler(io.BytesIO(data)).load()


def test_augmix_views_and_consistency_loss():
    import torch
    import train_augmix as am
    m = _disc_map(fail_share=0.0)
    m[15:25, 15:25] = 2
    rng = np.random.default_rng(0)
    x = am.augmix_input(m, rng, ("p_add", "coarsen"))
    assert x.shape == (2, 64, 64) and 0 <= x.min() and x.max() <= 1
    # a chain never uses a perturbation type that was left out
    for _ in range(20):
        assert set(am.random_op(rng, "p_drop")) == {"p_drop"}
    z = torch.randn(4, 9)
    assert float(am.jsd([z, z, z])) == pytest.approx(0, abs=1e-6)
    assert float(am.jsd([z, -z, z])) > 0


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
