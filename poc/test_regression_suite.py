"""Regression suite: the accepted model against the frozen failure fixtures (regression/).

Run: python -m pytest poc/test_regression_suite.py -q
The model checked is $REG_MODEL, or the accepted model recorded in regression/accepted.csv.
Thresholds come from the "S6" entry of regression/test_spec.json (the frozen test specification).
Every test skips while the suite has not been built.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import pytest

import regression

BUILT = (regression.SUITE / "fixtures.csv").exists() and (regression.SUITE / "fixture_maps.npz").exists()
ACCEPTED = regression.SUITE / "accepted.csv"
SPEC = regression.SUITE / "test_spec.json"
pytestmark = pytest.mark.skipif(not BUILT, reason="regression suite not built (python poc/regression.py build)")


def _model_name():
    if os.environ.get("REG_MODEL"):
        return os.environ["REG_MODEL"]
    if ACCEPTED.exists():
        return pd.read_csv(ACCEPTED)["model"].iloc[0]
    pytest.skip("no model to check: set REG_MODEL or accept a model")


@pytest.fixture(scope="module")
def result():
    from classifiers import get_classifier
    try:
        clf = get_classifier(_model_name())
    except FileNotFoundError as e:
        pytest.skip(f"model weights not available: {e}")
    return regression.evaluate(clf, *regression.load_suite())


def test_suite_files_are_consistent():
    fx, maps, clean, cmaps = regression.load_suite()
    assert len(fx) == len(maps) > 0 and len(clean) == len(cmaps) > 0
    assert fx["fixture_id"].is_unique
    assert set(fx["baseline_failure_type"]) <= {"escape", "misclass", "overkill"}
    for (_, r), m in zip(fx.iterrows(), maps):
        assert set(np.unique(m)) <= {0, 1, 2}


def test_no_regressions_against_accepted_model(result):
    if not ACCEPTED.exists():
        pytest.skip("no accepted model yet")
    outcomes, _ = result
    bad = regression.regressions(outcomes, pd.read_csv(ACCEPTED))
    assert bad.empty, f"{len(bad)} fixtures regressed: {bad['fixture_id'].tolist()[:20]}"


def test_meets_spec(result):
    if not SPEC.exists():
        pytest.skip("no frozen test specification yet (regression/test_spec.json)")
    _, totals = result
    failed = []
    for key, rule in json.loads(SPEC.read_text(encoding="utf-8"))["S6"].items():
        if not isinstance(rule, dict) or key not in totals:
            continue
        value = totals[key]
        if "max" in rule and value > rule["max"]:
            failed.append(f"{key} = {value:.3f} > {rule['max']}")
        if "min" in rule and value < rule["min"]:
            failed.append(f"{key} = {value:.3f} < {rule['min']}")
    assert not failed, "; ".join(failed)
