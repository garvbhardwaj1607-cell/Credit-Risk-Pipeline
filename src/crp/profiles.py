"""Dataset profiles: the only place that knows a particular dataset's quirks.

`prepare` runs on raw (string) bronze columns before generic typing (parse "36 months", "Dec-2015", ...).
`derive` builds gold features from typed silver columns.
`derived_numeric` lists the numeric columns `derive` creates, so feature lists stay in one place.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F


@dataclass(frozen=True)
class Profile:
    prepare: Callable[[DataFrame, dict[str, Any]], DataFrame]
    derive: Callable[[DataFrame, dict[str, Any]], DataFrame]
    derived_numeric: Callable[[dict[str, Any]], list[str]]


def _identity(df: DataFrame, cfg: dict[str, Any]) -> DataFrame:
    return df


# --------------------------------------------------------------------------- German Credit

GERMAN_DERIVED = [
    "amount_per_month",
    "log_amount",
    "monthly_burden",
    "amount_vs_purpose_median",
    "is_young",
    "is_long_term",
]


def _german_derive(df: DataFrame, cfg: dict[str, Any]) -> DataFrame:
    w = Window.partitionBy("purpose")
    return (
        df.withColumn("amount_per_month", F.col("amount") / F.greatest(F.col("duration"), F.lit(1.0)))
        .withColumn("log_amount", F.log1p("amount"))
        .withColumn("monthly_burden", F.col("amount_per_month") * F.col("installment_rate"))
        .withColumn(
            "amount_vs_purpose_median",
            F.col("amount") / F.greatest(F.percentile_approx("amount", 0.5).over(w), F.lit(1.0)),
        )
        .withColumn("is_young", (F.col("age") < 25).cast("double"))
        .withColumn("is_long_term", (F.col("duration") > 24).cast("double"))
    )


# --------------------------------------------------------------------------- Lending Club


def _parse_month_year(col: str) -> F.Column:
    """'Dec-2015' -> 2015-12-01 (date); unparseable -> null (never raises under ANSI mode)."""
    return F.try_to_timestamp(F.concat(F.lit("01-"), F.col(col)), F.lit("dd-MMM-yyyy")).cast("date")


def _strip_percent(df: DataFrame, columns: tuple[str, ...]) -> DataFrame:
    """'13.56%' -> '13.56' (percentage points, not 0.1356). Plain numbers pass through unchanged."""
    for c in columns:
        if c in df.columns:
            df = df.withColumn(c, F.regexp_replace(F.trim(F.col(c)), r"\s*%\s*$", ""))
    return df


def _lc_prepare(df: DataFrame, cfg: dict[str, Any]) -> DataFrame:
    return (
        # ' 36 months' -> '36'
        df.withColumn("term", F.regexp_extract("term", r"(\d+)", 1))
        # '< 1 year' -> '0', '10+ years' -> '10', 'n/a' -> '' (becomes null on cast)
        .withColumn(
            "emp_length",
            F.when(F.col("emp_length").rlike(r"^\s*<\s*1"), F.lit("0")).otherwise(
                F.regexp_extract("emp_length", r"(\d+)", 1)
            ),
        )
        .withColumn("issue_date", _parse_month_year("issue_d"))
        .withColumn("earliest_cr_date", _parse_month_year("earliest_cr_line"))
        # Some exports write '13.56%'; try_cast would turn that into null. Keep percentage points.
        .transform(lambda d: _strip_percent(d, ("int_rate", "revol_util")))
    )


def _lc_derived(cfg: dict[str, Any]) -> list[str]:
    cols = ["fico_avg", "loan_to_income", "log_annual_inc", "credit_history_months", "revol_bal_to_income"]
    if cfg.get("model", {}).get("include_lender_assigned", False):
        cols.append("installment_to_income")
    return cols


def _lc_derive(df: DataFrame, cfg: dict[str, Any]) -> DataFrame:
    inc = F.greatest(F.col("annual_inc"), F.lit(1.0))
    out = (
        df.withColumn("fico_avg", (F.col("fico_range_low") + F.col("fico_range_high")) / 2.0)
        .withColumn("loan_to_income", F.col("loan_amnt") / inc)
        .withColumn("log_annual_inc", F.log1p(F.greatest(F.col("annual_inc"), F.lit(0.0))))
        .withColumn("credit_history_months", F.months_between("issue_date", "earliest_cr_date"))
        .withColumn("revol_bal_to_income", F.col("revol_bal") / inc)
    )
    if "installment_to_income" in _lc_derived(cfg):
        out = out.withColumn("installment_to_income", F.col("installment") * 12.0 / inc)
    return out


PROFILES: dict[str, Profile] = {
    "german_credit": Profile(_identity, _german_derive, lambda cfg: list(GERMAN_DERIVED)),
    "lending_club": Profile(_lc_prepare, _lc_derive, _lc_derived),
}
_DEFAULT = Profile(_identity, _identity, lambda cfg: [])


def get_profile(cfg: dict[str, Any]) -> Profile:
    return PROFILES.get(cfg["dataset"]["name"], _DEFAULT)
