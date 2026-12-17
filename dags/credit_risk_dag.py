"""Daily credit-risk batch: bronze -> silver -> quality gate -> gold -> train -> score -> drift.

Each stage is a separate task so failures are retried in isolation and a failed quality gate
blocks everything downstream. Set CRP_HOME to the project root (defaults to this repo).
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from pathlib import Path

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG

CRP_HOME = os.getenv("CRP_HOME", str(Path(__file__).resolve().parent.parent))
CONFIG = os.getenv("CRP_CONFIG", f"{CRP_HOME}/configs/german_credit.yaml")
# Interpreter that has pyspark/xgboost installed (may differ from Airflow's own environment).
PYTHON = os.getenv("CRP_PYTHON", "python")

default_args = {"owner": "data-eng", "retries": 2, "retry_delay": timedelta(minutes=2)}

with DAG(
    dag_id="credit_risk_pipeline",
    description="Spark lakehouse + data quality + XGBoost training and batch scoring",
    schedule="@daily",
    start_date=datetime(2026, 12, 1),
    catchup=False,
    max_active_runs=1,
    default_args=default_args,
    tags=["credit-risk", "spark", "mlops"],
) as dag:
    tasks = {
        stage: BashOperator(
            task_id=stage,
            bash_command=(
                f"cd {CRP_HOME} && PYTHONPATH=src {PYTHON} -m crp.run_pipeline --config {CONFIG} --stage {stage}"
            ),
        )
        for stage in ["bronze", "silver", "quality", "gold", "train", "score", "drift"]
    }
    (
        tasks["bronze"]
        >> tasks["silver"]
        >> tasks["quality"]
        >> tasks["gold"]
        >> tasks["train"]
        >> tasks["score"]
        >> tasks["drift"]
    )
