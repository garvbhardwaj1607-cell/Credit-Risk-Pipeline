"""Gold layer: model-ready feature table with a deterministic split (hash or out-of-time)."""

from __future__ import annotations

from typing import Any

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from .config import layer_path
from .profiles import get_profile
from .silver import required_numeric


def excluded_columns(cfg: dict[str, Any]) -> set[str]:
    """Columns kept in silver for analysis but kept out of the model unless explicitly enabled."""
    ds = cfg["dataset"]
    if cfg.get("model", {}).get("include_lender_assigned", False):
        return set()
    return set(ds.get("lender_assigned", []))


def nullable_numeric(cfg: dict[str, Any]) -> list[str]:
    ds = cfg["dataset"]
    req, excl = set(required_numeric(ds)), excluded_columns(cfg)
    return [c for c in ds["numeric"] if c not in req and c not in excl]


def assign_split(df: DataFrame, cfg: dict[str, Any]) -> DataFrame:
    sp = cfg["split"]
    if sp.get("method", "hash") == "time":
        # Out-of-time: train on the past, validate on the next period, test on the one after.
        # Rows at/after `drop_from` are too recent to have mature outcomes: not used for fitting or metrics.
        t = F.col(sp["time_column"])
        split = F.when(t.isNull(), F.lit("unassigned"))
        if sp.get("train_from"):
            # Optional: skip the oldest loans (e.g. years when some fields were not collected yet).
            split = split.when(t < F.lit(str(sp["train_from"])).cast("date"), F.lit("excluded_early"))
        split = split.when(t < F.lit(str(sp["train_before"])).cast("date"), F.lit("train"))
        split = split.when(t < F.lit(str(sp["valid_before"])).cast("date"), F.lit("valid"))
        if sp.get("drop_from"):
            split = split.when(t >= F.lit(str(sp["drop_from"])).cast("date"), F.lit("unmatured"))
        return df.withColumn("split", split.otherwise(F.lit("test")))

    train_pct, valid_pct = int(sp["train_pct"]), int(sp["valid_pct"])
    # Hash split: stable across reruns and independent of partitioning, no shuffle needed.
    bucket = F.abs(F.xxhash64(F.col("application_id"))) % 100
    return df.withColumn(
        "split",
        F.when(bucket < train_pct, F.lit("train"))
        .when(bucket < train_pct + valid_pct, F.lit("valid"))
        .otherwise(F.lit("test")),
    )


def build_features(df: DataFrame, cfg: dict[str, Any]) -> DataFrame:
    """Pure transformation: profile-specific features, missing-value flags, split label."""
    out = get_profile(cfg).derive(df, cfg)
    for c in nullable_numeric(cfg):
        out = out.withColumn(f"{c}__missing", F.col(c).isNull().cast("double"))
    return assign_split(out, cfg)


def feature_columns(cfg: dict[str, Any]) -> tuple[list[str], list[str]]:
    """(numeric, categorical) model inputs.

    Protected attributes, the target and every column on the leakage blocklist are excluded by
    construction; if a config ever lists one as a feature this raises instead of silently training on it.
    """
    ds = cfg["dataset"]
    excl = excluded_columns(cfg)
    base = [c for c in ds["numeric"] if c not in excl]
    numeric = [*base, *get_profile(cfg).derived_numeric(cfg), *[f"{c}__missing" for c in nullable_numeric(cfg)]]
    categorical = [c for c in ds["categorical"] if c not in excl]

    banned = set(ds.get("leakage_blocklist", [])) | set(ds.get("protected", [])) | {ds["target"]["column"]}
    clash = sorted(banned & set(numeric + categorical))
    if clash:
        raise ValueError(f"Forbidden columns configured as model features: {clash}")
    return numeric, categorical


def run_gold(spark: SparkSession, cfg: dict[str, Any]) -> dict[str, int]:
    silver = spark.read.parquet(layer_path(cfg, "silver"))
    gold = build_features(silver, cfg)
    gold.write.mode("overwrite").partitionBy("split").parquet(layer_path(cfg, "gold"))
    g = spark.read.parquet(layer_path(cfg, "gold"))
    counts = {r["split"]: r["n"] for r in g.groupBy("split").agg(F.count("*").alias("n")).collect()}
    names = [*("train", "valid", "test"), *sorted(set(counts) - {"train", "valid", "test"})]
    return {f"gold_{s}_rows": counts.get(s, 0) for s in names}
