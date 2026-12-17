"""Silver layer: typed, standardized, de-duplicated rows.

Three outputs:
  silver             labeled, valid rows (what models train on)
  silver_rejects     rows that failed parsing or lack a required value (schema drift / junk / footers)
  silver_unresolved  valid rows whose outcome is not known yet (e.g. loans still open)
"""

from __future__ import annotations

from typing import Any

from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql import functions as F

from .bronze import latest_batch_id
from .config import layer_path
from .profiles import get_profile


def normalize_label(col: Column) -> Column:
    """'0 <= ... < 200 DM' -> '0_le_lt_200_dm'. Stable snake_case codes for categorical levels."""
    c = F.lower(F.trim(col))
    c = F.regexp_replace(c, "<=", " le ")
    c = F.regexp_replace(c, ">=", " ge ")
    c = F.regexp_replace(c, "<", " lt ")
    c = F.regexp_replace(c, ">", " gt ")
    c = F.regexp_replace(c, "[^a-z0-9]+", "_")
    return F.regexp_replace(c, "^_+|_+$", "")


def required_numeric(ds: dict[str, Any]) -> list[str]:
    """Numeric columns a row must have. Defaults to all of them; others may be null (imputed later)."""
    return list(ds.get("required_numeric") or ds["numeric"])


def clean(df: DataFrame, cfg: dict[str, Any]) -> tuple[DataFrame, DataFrame, DataFrame]:
    """Return (good, rejects, unresolved). Pure transformation so it is unit-testable without I/O."""
    ds = cfg["dataset"]
    id_col = ds.get("id_column") or "application_id"
    numeric, categorical = ds["numeric"], ds["categorical"]
    protected, passthrough = ds.get("protected", []), ds.get("passthrough", [])
    required = required_numeric(ds)
    tgt = ds["target"]

    typed = get_profile(cfg).prepare(df, cfg)
    for c in numeric:
        if c in required:
            typed = typed.withColumn(f"{c}__raw", F.col(c))
        # try_cast: Spark 4 runs ANSI mode, where a plain cast would crash the job on one bad value.
        typed = typed.withColumn(c, F.col(c).try_cast("double"))
    for c in categorical + protected:
        typed = typed.withColumn(c, normalize_label(F.col(c)))

    is_reject = F.col(id_col).isNull()
    for c in required:
        is_reject = is_reject | F.col(c).isNull()

    outcome = F.col(tgt["column"])
    label = F.when(outcome.isin(tgt["bad_values"]), F.lit(1)).when(outcome.isin(tgt["good_values"]), F.lit(0))
    typed = typed.withColumn("_is_reject", is_reject).withColumn("default_flag", label)

    keep = list(
        dict.fromkeys(
            [id_col, *numeric, *categorical, *protected, *passthrough, "default_flag", "_batch_id", "_ingest_ts"]
        )
    )

    def to_app_id(d: DataFrame) -> DataFrame:
        return d if id_col == "application_id" else d.withColumnRenamed(id_col, "application_id")

    rejects = typed.filter("_is_reject").select(
        id_col, tgt["column"], *[f"{c}__raw" for c in required if c != id_col], "_batch_id", "_ingest_ts"
    )
    ok = typed.filter(~F.col("_is_reject"))
    good = ok.filter(F.col("default_flag").isNotNull()).select(*keep).dropDuplicates([id_col])
    unresolved = (
        ok.filter(F.col("default_flag").isNull())
        .select(*[c for c in keep if c != "default_flag"], outcome.alias("outcome_raw"))
        .dropDuplicates([id_col])
    )
    return to_app_id(good), to_app_id(rejects), to_app_id(unresolved)


def run_silver(spark: SparkSession, cfg: dict[str, Any], batch_id: str | None = None) -> dict[str, int]:
    batch_id = batch_id or latest_batch_id(spark, cfg)
    bronze = spark.read.parquet(layer_path(cfg, "bronze")).filter(F.col("_batch_id") == batch_id)
    good, rejects, unresolved = clean(bronze, cfg)
    good.write.mode("overwrite").parquet(layer_path(cfg, "silver"))
    rejects.write.mode("overwrite").parquet(layer_path(cfg, "silver_rejects"))
    unresolved.write.mode("overwrite").parquet(layer_path(cfg, "silver_unresolved"))
    return {
        "silver_rows": spark.read.parquet(layer_path(cfg, "silver")).count(),
        "rejected_rows": spark.read.parquet(layer_path(cfg, "silver_rejects")).count(),
        "unresolved_rows": spark.read.parquet(layer_path(cfg, "silver_unresolved")).count(),
    }
