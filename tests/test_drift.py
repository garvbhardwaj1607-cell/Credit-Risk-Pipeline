import math

import pytest

from crp.drift import compute_psi, psi_from_counts, status_for, summarize


def test_psi_known_value_and_edge_cases():
    assert psi_from_counts([50, 50], [50, 50]) == pytest.approx(0.0)
    # (0.7-0.5)ln(0.7/0.5) + (0.3-0.5)ln(0.3/0.5) = 0.16946
    assert psi_from_counts([50, 50], [70, 30]) == pytest.approx(0.169459, abs=1e-5)
    assert math.isnan(psi_from_counts([0, 0], [1, 2]))
    assert psi_from_counts([100, 0], [0, 100]) > 5  # empty bins are floored, not infinite
    assert math.isfinite(psi_from_counts([100, 0], [0, 100]))


def _num(spark, values):
    return spark.createDataFrame([(v,) for v in values], "x double")


def test_numeric_psi_stable_vs_shifted(spark):
    ref = _num(spark, [float(i) for i in range(1000)])
    same = _num(spark, [float(i) for i in range(1000)])
    shifted = _num(spark, [float(i + 500) for i in range(1000)])
    assert compute_psi(ref, same, ["x"], [])["x"] < 0.01
    assert compute_psi(ref, shifted, ["x"], [])["x"] > 0.25


def test_change_in_missingness_is_detected(spark):
    ref = _num(spark, [float(i) for i in range(1000)])
    cur = _num(spark, [float(i) if i % 2 else None for i in range(1000)])  # half the values vanish
    assert compute_psi(ref, cur, ["x"], [])["x"] > 0.25


def _cat(spark, values):
    return spark.createDataFrame([(v,) for v in values], "c string")


def test_categorical_psi_detects_new_level(spark):
    ref = _cat(spark, ["a"] * 500 + ["b"] * 300 + ["c"] * 200)
    same = _cat(spark, ["a"] * 250 + ["b"] * 150 + ["c"] * 100)
    new_level = _cat(spark, ["a"] * 300 + ["b"] * 180 + ["c"] * 120 + ["z"] * 400)  # unseen level
    assert compute_psi(ref, same, [], ["c"])["c"] < 0.01
    assert compute_psi(ref, new_level, [], ["c"])["c"] > 0.25


def test_status_and_summary_thresholds():
    assert status_for(0.05, 0.1, 0.25) == "ok"
    assert status_for(0.10, 0.1, 0.25) == "warn"
    assert status_for(0.25, 0.1, 0.25) == "alert"
    assert status_for(float("nan"), 0.1, 0.25) == "unknown"
    s = summarize({"a": 0.02, "b": 0.12, "c": 0.4, "d": float("nan")}, score_psi=0.01, warn=0.1, alert=0.25)
    assert s["status"] == "alert" and s["features_checked"] == 3
    assert s["features_warn"] == 1 and s["features_alert"] == 1
    assert s["top_features"][0] == {"feature": "c", "psi": 0.4}
    assert summarize({"a": 0.01}, score_psi=0.3, warn=0.1, alert=0.25)["status"] == "alert"  # score drift alone alerts
