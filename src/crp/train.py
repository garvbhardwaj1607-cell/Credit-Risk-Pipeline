"""Train a logistic-regression baseline and distributed XGBoost (xgboost.spark); track in MLflow."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import mlflow
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import Imputer, OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import Column, DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from xgboost.spark import SparkXGBClassifier

from .config import layer_path
from .gold import feature_columns


def build_pipeline(estimator, numeric: list[str], categorical: list[str]) -> Pipeline:
    idx_cols = [f"{c}_idx" for c in categorical]
    ohe_cols = [f"{c}_ohe" for c in categorical]
    imp_cols = [f"{c}__imp" for c in numeric]
    return Pipeline(
        stages=[
            # Medians are learned from the TRAIN split only (the pipeline is fit on train), so no leakage.
            Imputer(inputCols=numeric, outputCols=imp_cols, strategy="median"),
            StringIndexer(inputCols=categorical, outputCols=idx_cols, handleInvalid="keep"),
            OneHotEncoder(inputCols=idx_cols, outputCols=ohe_cols, handleInvalid="keep"),
            VectorAssembler(inputCols=[*imp_cols, *ohe_cols], outputCol="features"),
            estimator,
        ]
    )


def with_score(pred: DataFrame) -> DataFrame:
    return pred.withColumn("p_default", vector_to_array("probability")[1])


def ks_statistic(pred: DataFrame) -> float:
    """KS = max separation between cumulative bad and good distributions (standard in credit risk)."""
    b = pred.withColumn("bin", F.floor(F.col("p_default") * 1000).cast("int"))
    agg = b.groupBy("bin").agg(F.sum("label").alias("bad"), (F.count("*") - F.sum("label")).alias("good"))
    tot = agg.agg(F.sum("bad").alias("b"), F.sum("good").alias("g")).first()
    w = Window.orderBy(F.col("bin").desc()).rowsBetween(Window.unboundedPreceding, 0)
    cum = agg.withColumn("cb", F.sum("bad").over(w) / F.lit(float(tot["b"]))).withColumn(
        "cg", F.sum("good").over(w) / F.lit(float(tot["g"]))
    )
    return float(cum.agg(F.max(F.abs(F.col("cb") - F.col("cg")))).first()[0])


def decile_cutoffs(scored: DataFrame) -> list[float]:
    return scored.approxQuantile("p_default", [i / 10 for i in range(1, 10)], 0.001)


def _logit(p: Column) -> Column:
    c = F.least(F.greatest(p, F.lit(1e-6)), F.lit(1 - 1e-6))
    return F.log(c / (1 - c))


def fit_platt(scored: DataFrame) -> dict[str, float]:
    """Platt scaling: logistic regression of the label on logit(raw score). Fit on VALIDATION data only.

    Monotonic (a > 0), so ranking metrics (AUC, KS, risk bands) are unchanged; only probabilities move.
    """
    d = scored.select(_logit(F.col("p_default")).alias("x"), F.col("label"))
    d = VectorAssembler(inputCols=["x"], outputCol="f").transform(d)
    m = LogisticRegression(featuresCol="f", labelCol="label", regParam=0.0, standardization=False, maxIter=200).fit(d)
    return {"a": float(m.coefficients[0]), "b": float(m.intercept)}


def apply_platt(df: DataFrame, platt: dict[str, float], col: str = "p_default", out: str = "p_calibrated") -> DataFrame:
    z = platt["a"] * _logit(F.col(col)) + platt["b"]
    return df.withColumn(out, 1.0 / (1.0 + F.exp(-z)))


def calibration_metrics(scored: DataFrame, col: str, bins: int = 10) -> dict[str, float]:
    """Brier score and expected calibration error (equal-width probability bins, weighted by size)."""
    brier = scored.agg(F.avg((F.col(col) - F.col("label")) ** 2)).first()[0]
    b = scored.withColumn("_bin", F.least(F.floor(F.col(col) * bins), F.lit(bins - 1)))
    rows = (
        b.groupBy("_bin").agg(F.count("*").alias("n"), F.avg("label").alias("obs"), F.avg(col).alias("pred")).collect()
    )
    total = sum(r["n"] for r in rows)
    ece = sum(abs(r["obs"] - r["pred"]) * r["n"] for r in rows) / max(total, 1)
    return {"brier": float(brier), "ece": float(ece)}


def assign_band(df: DataFrame, cuts: list[float], col: str = "p_default") -> DataFrame:
    """Risk band 1 (lowest risk) .. 10 (highest), using cutoffs frozen at training time."""
    expr = F.lit(len(cuts) + 1)
    for i in range(len(cuts) - 1, -1, -1):
        expr = F.when(F.col(col) <= cuts[i], F.lit(i + 1)).otherwise(expr)
    return df.withColumn("risk_band", expr)


def lift_table(scored: DataFrame, cuts: list[float]) -> list[dict]:
    banded = assign_band(scored, cuts)
    rows = (
        banded.groupBy("risk_band")
        .agg(
            F.count("*").alias("n"),
            F.avg("label").alias("observed_default_rate"),
            F.avg("p_default").alias("mean_score"),
        )
        .orderBy("risk_band")
        .collect()
    )
    return [r.asDict() for r in rows]


def evaluate(model: PipelineModel, df: DataFrame) -> tuple[dict[str, float], DataFrame]:
    scored = with_score(model.transform(df))
    roc = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="probability", metricName="areaUnderROC")
    pr = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="probability", metricName="areaUnderPR")
    auc = roc.evaluate(scored)
    return {"roc_auc": auc, "pr_auc": pr.evaluate(scored), "gini": 2 * auc - 1, "ks": ks_statistic(scored)}, scored


def group_report(scored: DataFrame, group_col: str) -> list[dict]:
    """Observed vs predicted risk by a protected attribute (audit only; never a model input)."""
    rows = (
        scored.groupBy(group_col)
        .agg(
            F.count("*").alias("n"),
            F.avg("label").alias("observed_default_rate"),
            F.avg("p_default").alias("mean_score"),
        )
        .orderBy(group_col)
        .collect()
    )
    return [r.asDict() for r in rows]


def run_training(spark: SparkSession, cfg: dict[str, Any]) -> dict[str, Any]:
    numeric, categorical = feature_columns(cfg)
    gold = spark.read.parquet(layer_path(cfg, "gold")).withColumn("label", F.col("default_flag").cast("double"))
    train, valid, test = (gold.filter(F.col("split") == s).cache() for s in ("train", "valid", "test"))

    pos = train.filter("label = 1").count()
    neg = train.count() - pos
    xp = cfg["model"]["xgboost"]
    seed = cfg["model"]["seed"]

    candidates = {
        "logreg_baseline": LogisticRegression(featuresCol="features", labelCol="label", maxIter=100, regParam=0.01),
        "xgboost_spark": SparkXGBClassifier(
            features_col="features",
            label_col="label",
            num_workers=xp["num_workers"],
            n_estimators=xp["n_estimators"],
            max_depth=xp["max_depth"],
            learning_rate=xp["learning_rate"],
            subsample=xp["subsample"],
            colsample_bytree=xp["colsample_bytree"],
            scale_pos_weight=neg / max(pos, 1),
            random_state=seed,
        ),
    }

    Path(cfg["paths"]["artifacts"]).mkdir(parents=True, exist_ok=True)
    Path(cfg["paths"]["mlflow_artifacts"]).mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(cfg["paths"]["mlflow_db"])
    exp_name = "credit-risk"
    if mlflow.get_experiment_by_name(exp_name) is None:
        mlflow.create_experiment(exp_name, artifact_location=Path(cfg["paths"]["mlflow_artifacts"]).resolve().as_uri())
    mlflow.set_experiment(exp_name)

    results: dict[str, dict] = {}
    models: dict[str, PipelineModel] = {}
    for name, est in candidates.items():
        with mlflow.start_run(run_name=name):
            t0 = time.time()
            model = build_pipeline(est, numeric, categorical).fit(train)
            fit_s = time.time() - t0
            v_metrics, v_scored = evaluate(model, valid)
            t_metrics, t_scored = evaluate(model, test)
            cuts = decile_cutoffs(v_scored)
            platt = fit_platt(v_scored)  # fitted on validation; evaluated on the untouched test split
            calib = {
                "raw": calibration_metrics(t_scored, "p_default"),
                "calibrated": calibration_metrics(apply_platt(t_scored, platt), "p_calibrated"),
            }

            mlflow.log_params(
                {
                    "model": name,
                    "n_train": pos + neg,
                    "train_default_rate": round(pos / (pos + neg), 4),
                    "n_features_numeric": len(numeric),
                    "n_features_categorical": len(categorical),
                    "seed": seed,
                    **({f"xgb_{k}": v for k, v in xp.items()} if name == "xgboost_spark" else {}),
                }
            )
            mlflow.log_metrics(
                {
                    **{f"valid_{k}": v for k, v in v_metrics.items()},
                    **{f"test_{k}": v for k, v in t_metrics.items()},
                    **{f"test_{k}_raw": v for k, v in calib["raw"].items()},
                    **{f"test_{k}_calibrated": v for k, v in calib["calibrated"].items()},
                    "fit_seconds": fit_s,
                }
            )
            mlflow.log_dict(platt, "platt_calibration.json")
            mlflow.log_dict(lift_table(t_scored, cuts), "test_lift_by_risk_band.json")
            mlflow.log_dict({"numeric": numeric, "categorical": categorical}, "features.json")
            for p in cfg["dataset"].get("protected", []):
                mlflow.log_dict(group_report(t_scored, p), f"test_audit_by_{p}.json")

            model_dir = str(Path(cfg["paths"]["artifacts"]) / "models" / name)
            model.write().overwrite().save(model_dir)
            mlflow.log_artifacts(model_dir, "model")
            results[name] = {
                "valid": v_metrics,
                "test": t_metrics,
                "fit_seconds": fit_s,
                "model_dir": model_dir,
                "cuts": cuts,
                "platt": platt,
                "calibration": calib,
            }
            models[name] = model

    # Champion is selected on the VALIDATION set only; test metrics are reported, never used to choose.
    champion = max(results, key=lambda n: results[n]["valid"]["roc_auc"])
    info = {
        "champion": champion,
        **results[champion],
        "all": {
            k: {"valid": v["valid"], "test": v["test"], "calibration": v["calibration"]} for k, v in results.items()
        },
    }
    Path(cfg["paths"]["artifacts"], "champion.json").write_text(json.dumps(info, indent=2))
    return info
