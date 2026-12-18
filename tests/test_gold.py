import datetime as dt

import pytest

from crp.config import load_config
from crp.gold import assign_split, build_features, feature_columns, nullable_numeric
from crp.profiles import get_profile


def _silver(spark, n=400):
    rows = [
        (str(i), 12.0 + i % 30, 1000.0 + 37 * i, float(1 + i % 4), float(20 + i % 50), "car" if i % 2 else "radio", "ok", "yes", i % 2)
        for i in range(n)
    ]  # fmt: skip
    cols = [
        "application_id",
        "duration",
        "amount",
        "installment_rate",
        "age",
        "purpose",
        "status",
        "foreign_worker",
        "default_flag",
    ]
    return spark.createDataFrame(rows, cols)


def test_features_and_split_are_deterministic(spark, cfg):
    a = build_features(_silver(spark), cfg)
    b = build_features(_silver(spark), cfg)
    sa = {r["application_id"]: r["split"] for r in a.select("application_id", "split").collect()}
    sb = {r["application_id"]: r["split"] for r in b.select("application_id", "split").collect()}
    assert sa == sb
    shares = {s: sum(v == s for v in sa.values()) / len(sa) for s in ("train", "valid", "test")}
    assert 0.6 < shares["train"] < 0.8 and shares["valid"] > 0.05 and shares["test"] > 0.05


def test_derived_features_values(spark, cfg):
    row = build_features(_silver(spark), cfg).filter("application_id = '0'").first()
    assert row["amount_per_month"] == row["amount"] / row["duration"]
    assert row["is_young"] in (0.0, 1.0)
    assert row["amount_vs_purpose_median"] > 0


def test_protected_attributes_never_become_features(cfg):
    numeric, categorical = feature_columns(cfg)
    assert "foreign_worker" not in numeric + categorical


def test_time_split_assigns_by_issue_date_and_drops_unmatured(spark, lc_cfg):
    d = dt.date
    df = spark.createDataFrame(
        [("a", d(2015, 10, 1)), ("b", d(2015, 11, 15)), ("c", d(2015, 12, 20)), ("d", d(2016, 2, 1)), ("e", None)],
        "application_id string, issue_date date",
    )
    got = {r["application_id"]: r["split"] for r in assign_split(df, lc_cfg).collect()}
    assert got == {"a": "train", "b": "valid", "c": "test", "d": "unmatured", "e": "unassigned"}


def test_lending_club_features_and_missing_flags(spark, lc_cfg):
    df = spark.createDataFrame(
        [
            (
                "1",
                10000.0,
                36.0,
                50000.0,
                None,
                700.0,
                704.0,
                5000.0,
                13.9,
                340.0,
                "other",
                "c",
                dt.date(2015, 12, 1),
                dt.date(2005, 12, 1),
            )
        ],
        "application_id string, loan_amnt double, term double, annual_inc double, emp_length double, fico_range_low double, "
        "fico_range_high double, revol_bal double, int_rate double, installment double, purpose string, grade string, "
        "issue_date date, earliest_cr_date date",
    )
    r = build_features(df, lc_cfg).first()
    assert r["fico_avg"] == 702.0
    assert r["loan_to_income"] == pytest.approx(0.2)
    assert r["credit_history_months"] == pytest.approx(120.0)  # exactly 10 years
    assert r["emp_length__missing"] == 1.0
    assert nullable_numeric(lc_cfg) == ["emp_length", "revol_bal"]  # lender-assigned ones excluded
    assert "installment_to_income" not in get_profile(lc_cfg).derived_numeric(lc_cfg)


def test_lender_assigned_columns_are_opt_in(lc_cfg):
    numeric, categorical = feature_columns(lc_cfg)
    assert not {"int_rate", "installment", "grade"} & set(numeric + categorical)
    lc_cfg["model"]["include_lender_assigned"] = True
    numeric, categorical = feature_columns(lc_cfg)
    assert {"int_rate", "installment", "installment_to_income"} <= set(numeric) and "grade" in categorical


def test_feature_guard_raises_if_a_leaky_column_is_configured(lc_cfg):
    lc_cfg["dataset"]["numeric"].append("total_pymnt")  # post-origination -> must never be a feature
    with pytest.raises(ValueError, match="total_pymnt"):
        feature_columns(lc_cfg)


def test_real_lending_club_config_has_no_leakage():
    from pathlib import Path

    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "lending_club.yaml")
    ds = cfg["dataset"]
    block = set(ds["leakage_blocklist"])
    configured = set(ds["numeric"]) | set(ds["categorical"]) | set(ds["passthrough"])
    assert not block & configured, f"leaky columns configured: {sorted(block & configured)}"
    for include in (False, True):
        cfg["model"]["include_lender_assigned"] = include
        numeric, categorical = feature_columns(cfg)  # raises on any forbidden feature
        assert not block & set(numeric + categorical)
    assert {"loan_status", "total_pymnt", "recoveries", "last_pymnt_d", "hardship_flag"} <= block


def test_train_from_excludes_oldest_loans_from_every_split(spark, lc_cfg):
    import copy
    import datetime as dt

    from crp.gold import assign_split

    cfg = copy.deepcopy(lc_cfg)
    cfg["split"] = {
        "method": "time",
        "time_column": "issue_date",
        "train_from": "2013-01-01",
        "train_before": "2015-01-01",
        "valid_before": "2016-01-01",
        "drop_from": "2017-01-01",
    }
    dates = [
        dt.date(2011, 6, 1),
        dt.date(2013, 1, 1),
        dt.date(2014, 12, 1),
        dt.date(2015, 5, 1),
        dt.date(2016, 5, 1),
        dt.date(2017, 3, 1),
    ]
    df = spark.createDataFrame([(d,) for d in dates], "issue_date date")
    got = {r["issue_date"]: r["split"] for r in assign_split(df, cfg).collect()}
    assert [got[d] for d in dates] == ["excluded_early", "train", "train", "valid", "test", "unmatured"]
