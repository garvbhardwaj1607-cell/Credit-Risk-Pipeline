import pytest

from crp.quality import DataQualityError, Suite, enforce


def test_suite_passes_on_clean_data(spark):
    df = spark.createDataFrame([(1, 25, 0), (2, 40, 1), (3, 33, 0)], ["id", "age", "y"])
    res = (
        Suite("t")
        .expect_min_rows(3)
        .expect_not_null(["id", "age"])
        .expect_unique("id")
        .expect_between("age", 18, 100)
        .expect_in_set("y", [0, 1])
        .run(df)
    )
    assert all(r.passed for r in res)


def test_suite_detects_each_failure_mode(spark):
    df = spark.createDataFrame([(1, 25, 0), (1, 150, 2), (3, None, 0)], ["id", "age", "y"])
    res = {
        r.name: r
        for r in Suite("t")
        .expect_min_rows(5)
        .expect_not_null(["age"])
        .expect_unique("id")
        .expect_between("age", 18, 100)
        .expect_in_set("y", [0, 1])
        .run(df)
    }
    assert not res["min_rows>=5"].passed
    assert not res["not_null(age)"].passed
    assert not res["unique(id)"].passed
    assert not res["between(age,18,100)"].passed
    assert not res["in_set(y)"].passed


def test_enforce_raises_only_on_error_severity(spark, tmp_path):
    df = spark.createDataFrame([(1,), (2,)], ["id"])
    warn_only = Suite("t").expect_min_rows(10, severity="warn").run(df)
    enforce(warn_only, str(tmp_path / "r.json"))  # must not raise
    blocking = Suite("t").expect_min_rows(10, severity="error").run(df)
    with pytest.raises(DataQualityError):
        enforce(blocking)
