"""Batch scoring job: load the champion model, score the gold table, write a scores table."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import xgboost.spark  # noqa: F401  (registers model classes so PipelineModel.load can resolve them)
from pyspark.ml import PipelineModel
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from .config import layer_path
from .train import apply_platt, assign_band, with_score


def run_scoring(spark: SparkSession, cfg: dict[str, Any]) -> dict[str, Any]:
    champ = json.loads(Path(cfg["paths"]["artifacts"], "champion.json").read_text())
    model = PipelineModel.load(champ["model_dir"])
    gold = spark.read.parquet(layer_path(cfg, "gold")).withColumn("label", F.col("default_flag").cast("double"))

    scored = apply_platt(assign_band(with_score(model.transform(gold)), champ["cuts"]), champ["platt"])
    out = scored.select(
        "application_id",
        "split",
        F.col("p_default").alias("p_default"),  # raw model score: use for ranking and risk bands
        F.col("p_calibrated").alias("p_default_calibrated"),  # Platt-scaled probability
        "risk_band",
        F.lit(champ["champion"]).alias("model_name"),
        F.current_timestamp().alias("scored_at"),
    )
    out.write.mode("overwrite").parquet(layer_path(cfg, "scores"))
    n = spark.read.parquet(layer_path(cfg, "scores")).count()
    return {"scored_rows": n, "model": champ["champion"]}
