"""Bronze layer: land the raw source as-is (all strings) plus lineage columns. Append-only."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from .config import layer_path


def new_batch_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")


def run_bronze(spark: SparkSession, cfg: dict[str, Any], batch_id: str | None = None) -> str:
    ds = cfg["dataset"]
    batch_id = batch_id or new_batch_id()

    raw: DataFrame = (
        spark.read.option("header", True)
        .option("quote", '"')
        .option("escape", '"')
        # Quoted fields may contain newlines (free-text columns). Slower: such files cannot be split.
        .option("multiLine", bool(ds.get("csv_multiline", False)))
        .csv(ds["source_path"])  # no inferSchema: bronze keeps everything as string
    )
    df = (
        raw.withColumn("_ingest_ts", F.current_timestamp())
        .withColumn("_source_file", F.col("_metadata.file_path"))
        .withColumn("_batch_id", F.lit(batch_id))
    )
    if not ds.get("id_column"):
        # Source has no key; generate a unique one (unique, not stable across re-reads).
        df = df.withColumn("application_id", F.monotonically_increasing_id().cast("string"))

    out = layer_path(cfg, "bronze")
    df.write.mode("append").partitionBy("_batch_id").parquet(out)
    return batch_id


def latest_batch_id(spark: SparkSession, cfg: dict[str, Any]) -> str:
    bronze = spark.read.parquet(layer_path(cfg, "bronze"))
    return bronze.agg(F.max("_batch_id")).first()[0]
