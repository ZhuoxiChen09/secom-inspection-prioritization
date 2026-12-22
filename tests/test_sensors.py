"""Checks for the sensor-shift and sensor-persistence code."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from drop_shifted import sensors_to_drop, shift_scores  # noqa: E402
from sensors import CLFS, persistence, reliance_summary, sensor_effects  # noqa: E402


def data(n=400, k=20):
    rng = np.random.default_rng(0)
    y = (rng.random(n) < 0.15).astype(int)
    return pd.DataFrame(rng.normal(size=(n, k)), columns=[f"s{i}" for i in range(k)]), y, rng


def test_shifted_sensors_are_dropped_and_constants_are_ignored():
    X, y, _ = data()
    X.loc[200:, ["s3", "s7"]] += 3
    X["flat"] = 1.0
    shift = shift_scores(X, y)
    assert "flat" not in shift.index
    assert set(shift.nlargest(2).index) == {"s3", "s7"}
    drop, rand = sensors_to_drop(shift, "shifted", 0, 0), sensors_to_drop(shift, "random", 1, 0)
    assert {"s3", "s7"} <= set(drop)
    assert len(drop) == len(set(rand)) == 10


def test_shift_ignores_a_changing_failure_rate():
    X, y, _ = data()
    y[:200] = np.arange(200) % 2                 # many failures early, few late
    X["s0"] += 5 * y                             # the sensor only reflects the label
    assert shift_scores(X, y)["s0"] < 0.3


def test_effects_match_sklearn_auc_with_missing_values():
    X, y, rng = data()
    v = X.to_numpy().round(1)
    v[rng.random(v.shape) < 0.1] = np.nan
    got = sensor_effects(v, y)
    for j in range(v.shape[1]):
        ok = ~np.isnan(v[:, j])
        assert np.isclose(got[j], roc_auc_score(y[ok], v[ok, j]) - 0.5)


def test_persistence_is_calibrated_and_detects_a_changed_relationship():
    stable, changed = [], []
    for seed in range(40):
        rng = np.random.default_rng(seed)
        y = (rng.random(400) < 0.15).astype(int)
        noise, w = rng.normal(size=(400, 30)), 0.3 * rng.normal(size=30)
        flip = np.where(np.arange(400) < 200, 1, -1)
        stable.append(persistence(pd.DataFrame(noise + np.outer(y, w)), y, 200, 19)[3])
        changed.append(persistence(pd.DataFrame(noise + np.outer(y * flip, w)), y, 200, 19)[3])
    assert np.mean(np.array(stable) <= 0.05) <= 0.15      # expected 0.05
    assert np.mean(np.array(changed) <= 0.05) >= 0.9


def test_unused_sensors_never_count_as_top_sensors():
    rel = pd.DataFrame([(b, c, f"s{i}", 1.0 if i == b % 2 else 0.0)
                        for b in range(3) for c in CLFS for i in range(30)],
                       columns=["block", "classifier", "sensor", "reliance"])
    shift = pd.DataFrame({"block": [0, 1, 2], "sensor": ["s0", "s1", "s0"], "dropped": True})
    overlap, common = reliance_summary(rel, shift)
    assert (overlap.mean_top_size == 1).all() and (overlap.kept == 0).all()
    assert (overlap.dropped_share == 1).all()
    assert set(common.sensor) == {"s0", "s1"}
