import pytest
from pyspark.sql import SparkSession


@pytest.fixture(scope="session")
def spark():
    s = (
        SparkSession.builder.master("local[2]")
        .appName("crp-tests")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    s.sparkContext.setLogLevel("ERROR")
    yield s
    s.stop()


@pytest.fixture()
def cfg():
    return {
        "dataset": {
            "name": "german_credit",
            "id_column": None,
            "target": {"column": "credit_risk", "bad_values": ["0"], "good_values": ["1"]},
            "numeric": ["duration", "amount", "installment_rate", "age"],
            "categorical": ["purpose", "status"],
            "protected": ["foreign_worker"],
        },
        "quality": {"min_rows": 3, "default_rate_min": 0.05, "default_rate_max": 0.95, "max_reject_fraction": 0.5},
        "split": {"train_pct": 70, "valid_pct": 15},
    }


@pytest.fixture()
def lc_cfg():
    """Small Lending Club-shaped config (same profile, fewer columns) for fast unit tests."""
    return {
        "dataset": {
            "name": "lending_club",
            "id_column": "id",
            "target": {
                "column": "loan_status",
                "bad_values": ["Charged Off", "Default"],
                "good_values": ["Fully Paid"],
            },
            "required_numeric": ["loan_amnt", "term", "annual_inc", "fico_range_low", "fico_range_high"],
            "numeric": [
                "loan_amnt",
                "term",
                "annual_inc",
                "emp_length",
                "fico_range_low",
                "fico_range_high",
                "revol_bal",
                "int_rate",
                "installment",
            ],
            "categorical": ["purpose", "grade"],
            "protected": [],
            "passthrough": ["issue_date", "earliest_cr_date"],
            "lender_assigned": ["int_rate", "installment", "grade"],
            "leakage_blocklist": ["loan_status", "total_pymnt", "recoveries"],
        },
        "quality": {"min_rows": 1, "default_rate_min": 0.0, "default_rate_max": 1.0, "max_reject_fraction": 1.0},
        "split": {
            "method": "time",
            "time_column": "issue_date",
            "train_before": "2015-11-01",
            "valid_before": "2015-12-01",
            "drop_from": "2016-02-01",
        },
        "model": {"include_lender_assigned": False},
    }
