import datetime as dt

from pyspark.sql import functions as F

from crp.silver import clean, normalize_label

COLS = [
    "application_id", "duration", "amount", "installment_rate", "age", "purpose", "status",
    "foreign_worker", "credit_risk", "_batch_id", "_ingest_ts",
]  # fmt: skip


def _df(spark, rows):
    return spark.createDataFrame(rows, COLS)


def test_normalize_label_makes_stable_codes(spark):
    df = spark.createDataFrame([("0 <= ... < 200 DM",), ("... >= 7 years",), ("unknown/no savings account",)], ["v"])
    out = [r[0] for r in df.select(normalize_label(df.v)).collect()]
    assert out == ["0_le_lt_200_dm", "ge_7_years", "unknown_no_savings_account"]


def test_clean_types_target_and_rejects(spark, cfg):
    rows = [
        ("1", "12", "1000", "2", "30", "Car (new)", "< 0 DM", "yes", "0", "b1", "2026-12-15"),
        ("2", "24", "2500", "3", "41", "Radio/TV", "no checking", "no", "1", "b1", "2026-12-15"),
        ("3", "abc", "900", "1", "25", "Car (new)", "< 0 DM", "yes", "1", "b1", "2026-12-15"),  # unparseable
        ("1", "12", "1000", "2", "30", "Car (new)", "< 0 DM", "yes", "0", "b1", "2026-12-15"),  # duplicate id
    ]
    good, rejects, unresolved = clean(_df(spark, rows), cfg)
    got = {r["application_id"]: r for r in good.collect()}
    assert set(got) == {"1", "2"}  # dedup + reject removed
    assert got["1"]["default_flag"] == 1 and got["2"]["default_flag"] == 0  # raw 0 == default
    assert got["1"]["purpose"] == "car_new"
    assert isinstance(got["1"]["amount"], float)
    assert rejects.count() == 1
    assert unresolved.count() == 0


LC_COLS = [
    "id", "loan_amnt", "term", "annual_inc", "emp_length", "fico_range_low", "fico_range_high", "revol_bal",
    "int_rate", "installment", "purpose", "grade", "issue_d", "earliest_cr_line", "loan_status",
    "_batch_id", "_ingest_ts",
]  # fmt: skip


def _lc(spark, rows):
    return spark.createDataFrame(rows, LC_COLS)


def test_lending_club_parsing_labels_unresolved_and_footer(spark, lc_cfg):
    rows = [
        ("1", "10000", " 36 months", "55000", "10+ years", "700", "704", "5000", "13.9", "340", "Debt Consolidation", "C", "Dec-2015", "Aug-2003", "Fully Paid", "b", "t"),
        ("2", "8000", " 60 months", "40000", "< 1 year", "680", "684", "900", "18.2", "200", "Credit Card", "D", "Oct-2015", "Jan-2010", "Charged Off", "b", "t"),
        ("3", "5000", " 36 months", "30000", "n/a", "690", "694", "100", "11.0", "160", "Other", "B", "Nov-2015", "Jun-2001", "Current", "b", "t"),
        ("Total amount funded in policy code 1: 123456", None, None, None, None, None, None, None, None, None, None, None, None, None, None, "b", "t"),
    ]  # fmt: skip
    good, rejects, unresolved = clean(_lc(spark, rows), lc_cfg)
    g = {r["application_id"]: r for r in good.collect()}
    assert set(g) == {"1", "2"}
    assert g["1"]["default_flag"] == 0 and g["2"]["default_flag"] == 1
    assert g["1"]["term"] == 36.0 and g["2"]["term"] == 60.0
    assert g["1"]["emp_length"] == 10.0 and g["2"]["emp_length"] == 0.0  # "10+ years", "< 1 year"
    assert g["1"]["issue_date"] == dt.date(2015, 12, 1)  # 'Dec-2015' parsed with English month names
    assert g["1"]["earliest_cr_date"] == dt.date(2003, 8, 1)
    assert g["1"]["purpose"] == "debt_consolidation"
    # open loan: valid row but no outcome -> unresolved, and a null optional numeric does not reject it
    u = unresolved.collect()
    assert [r["application_id"] for r in u] == ["3"] and u[0]["emp_length"] is None
    assert u[0]["outcome_raw"] == "Current"
    # the summary footer row that ships inside the real file is rejected, not crashed on
    assert rejects.count() == 1


def test_unparseable_date_becomes_null_not_a_crash(spark, lc_cfg):
    rows = [
        (
            "9",
            "1000",
            " 36 months",
            "1000",
            "1 year",
            "700",
            "704",
            "0",
            "9",
            "30",
            "Other",
            "A",
            "garbage",
            "also-bad",
            "Fully Paid",
            "b",
            "t",
        )
    ]
    good, _, _ = clean(_lc(spark, rows), lc_cfg)
    r = good.first()
    assert r["issue_date"] is None and r["earliest_cr_date"] is None


def test_lending_club_percent_signs_are_stripped_not_nulled(spark, lc_cfg):
    from crp.profiles import _strip_percent

    df = spark.createDataFrame(
        [("13.56%", "29.7 %"), ("11.99", "19.2"), (" 5.32% ", ""), ("7.0", None)], "int_rate string, revol_util string"
    )
    rows = _strip_percent(df, ("int_rate", "revol_util")).select(
        F.col("int_rate").try_cast("double").alias("r"), F.col("revol_util").try_cast("double").alias("u")
    )
    out = [(r["r"], r["u"]) for r in rows.collect()]
    assert out == [(13.56, 29.7), (11.99, 19.2), (5.32, None), (7.0, None)]  # points preserved, blanks stay null
