"""CLI entrypoint. One stage per invocation so Airflow (or cron) can orchestrate them independently.

python -m crp.run_pipeline --config configs/german_credit.yaml --stage all
"""

from __future__ import annotations

import argparse
import json
import time

from .bronze import run_bronze
from .config import load_config
from .drift import run_drift
from .gold import run_gold
from .quality import run_quality
from .score import run_scoring
from .silver import run_silver
from .spark import get_spark
from .train import run_training

STAGES = ["bronze", "silver", "quality", "gold", "train", "score", "drift"]


def run_stage(stage: str, spark, cfg) -> dict:
    t0 = time.time()
    if stage == "bronze":
        out = {"batch_id": run_bronze(spark, cfg)}
    elif stage == "silver":
        out = run_silver(spark, cfg)
    elif stage == "quality":
        res = run_quality(spark, cfg)
        out = {"checks": len(res), "passed": sum(r.passed for r in res)}
    elif stage == "gold":
        out = run_gold(spark, cfg)
    elif stage == "train":
        info = run_training(spark, cfg)
        out = {
            "champion": info["champion"],
            "valid": info["valid"],
            "test": info["test"],
            "calibration": info["calibration"],
        }
    elif stage == "score":
        out = run_scoring(spark, cfg)
    elif stage == "drift":
        out = run_drift(spark, cfg)
    else:
        raise ValueError(stage)
    out["seconds"] = round(time.time() - t0, 2)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--stage", default="all", choices=[*STAGES, "all"])
    a = p.parse_args()
    cfg = load_config(a.config)
    spark = get_spark(shuffle_partitions=cfg["spark"]["shuffle_partitions"])
    for stage in STAGES if a.stage == "all" else [a.stage]:
        print(f"[{stage}] {json.dumps(run_stage(stage, spark, cfg), default=str)}", flush=True)
    spark.stop()


if __name__ == "__main__":
    main()
