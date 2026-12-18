"""Drift monitoring with the Population Stability Index (PSI).

Every non-train split (later periods) is compared with the training population, for each model feature
and for the model score. Rule of thumb used in credit risk: PSI < 0.10 stable, 0.10-0.25 moderate shift,
>= 0.25 significant shift. Numeric features are binned on the REFERENCE deciles, with a separate bin for
nulls, so a change in missingness is detected too. Categorical features use the reference's top levels,
an "other" bucket (which catches brand-new levels) and a null bucket.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from .config import layer_path
from .gold import feature_columns

EPS = 1e-4  # floor for empty bins so the log is defined


class DriftAlertError(RuntimeError):
    pass


def psi_from_counts(ref: list[int], cur: list[int]) -> float:
    rt, ct = sum(ref), sum(cur)
    if rt == 0 or ct == 0:
        return float("nan")
    total = 0.0
    for r, c in zip(ref, cur, strict=True):
        rp, cp = max(r / rt, EPS), max(c / ct, EPS)
        total += (cp - rp) * math.log(cp / rp)
    return total


def _decile_edges(ref: DataFrame, cols: list[str]) -> dict[str, list[float]]:
    if not cols:
        return {}
    quantiles = ref.approxQuantile(cols, [i / 10 for i in range(1, 10)], 0.001)
    out: dict[str, list[float]] = {}
    for c, q in zip(cols, quantiles, strict=True):
        edges = sorted({float(v) for v in q if v == v})  # drop NaN, de-duplicate
        if edges:
            out[c] = edges
    return out


def _numeric_bins(df: DataFrame, edges: dict[str, list[float]]) -> dict[str, list[int]]:
    """Counts per bin (<=e0, (e0,e1], ..., >e_last, null) for every column in ONE pass over the data."""
    exprs = [F.count(F.lit(1)).alias("__n")]
    for c, es in edges.items():
        x = F.col(c)
        exprs.append(F.count(x).alias(f"{c}__nn"))
        exprs += [F.sum((x <= e).cast("long")).alias(f"{c}__le{i}") for i, e in enumerate(es)]
    row = df.agg(*exprs).first().asDict()
    out: dict[str, list[int]] = {}
    for c, es in edges.items():
        n, nn = row["__n"], row[f"{c}__nn"]
        cum = [row[f"{c}__le{i}"] or 0 for i in range(len(es))]
        out[c] = [cum[0], *[cum[i] - cum[i - 1] for i in range(1, len(es))], nn - cum[-1], n - nn]
    return out


def _category_counts(df: DataFrame, col: str) -> dict[Any, int]:
    return {r["v"]: r["n"] for r in df.groupBy(F.col(col).alias("v")).agg(F.count("*").alias("n")).collect()}


def _category_vector(counts: dict[Any, int], levels: list[Any]) -> list[int]:
    known = sum(counts.get(lv, 0) for lv in levels)
    nulls = counts.get(None, 0)
    other = sum(counts.values()) - known - nulls
    return [*[counts.get(lv, 0) for lv in levels], other, nulls]


def compute_psi(
    ref: DataFrame, cur: DataFrame, numeric: list[str], categorical: list[str], top_levels: int = 20
) -> dict[str, float]:
    """PSI per feature (NaN where a side is empty). Pure function of two DataFrames."""
    edges = _decile_edges(ref, numeric)
    ref_bins, cur_bins = _numeric_bins(ref, edges), _numeric_bins(cur, edges)
    out = {c: psi_from_counts(ref_bins[c], cur_bins[c]) for c in edges}
    for c in categorical:
        rc, cc = _category_counts(ref, c), _category_counts(cur, c)
        levels = [k for k, _ in sorted(((k, v) for k, v in rc.items() if k is not None), key=lambda kv: -kv[1])]
        levels = levels[:top_levels]
        out[c] = psi_from_counts(_category_vector(rc, levels), _category_vector(cc, levels))
    return out


def status_for(value: float, warn: float, alert: float) -> str:
    if value != value:  # NaN
        return "unknown"
    return "alert" if value >= alert else "warn" if value >= warn else "ok"


def summarize(psis: dict[str, float], score_psi: float, warn: float, alert: float, top: int = 10) -> dict[str, Any]:
    valid = {k: v for k, v in psis.items() if v == v}
    ranked = sorted(valid.items(), key=lambda kv: -kv[1])
    worst = max([*valid.values(), score_psi if score_psi == score_psi else 0.0], default=0.0)
    return {
        "status": status_for(worst, warn, alert),
        "score_psi": score_psi,
        "max_feature_psi": ranked[0][1] if ranked else 0.0,
        "features_checked": len(valid),
        "features_warn": sum(warn <= v < alert for v in valid.values()),
        "features_alert": sum(v >= alert for v in valid.values()),
        "top_features": [{"feature": k, "psi": round(v, 4)} for k, v in ranked[:top]],
    }


def run_drift(spark: SparkSession, cfg: dict[str, Any]) -> dict[str, Any]:
    d = cfg.get("drift", {})
    warn, alert = float(d.get("warn", 0.10)), float(d.get("alert", 0.25))
    numeric, categorical = feature_columns(cfg)

    gold = spark.read.parquet(layer_path(cfg, "gold"))
    scores = spark.read.parquet(layer_path(cfg, "scores")).select("split", "p_default")
    ref, ref_scores = gold.filter(F.col("split") == "train"), scores.filter(F.col("split") == "train")
    periods = sorted(
        r["split"] for r in gold.select("split").distinct().collect() if r["split"] not in ("train", "excluded_early")
    )

    report: dict[str, Any] = {
        "reference": "train",
        "reference_rows": ref.count(),
        "thresholds": {"warn": warn, "alert": alert},
        "periods": {},
    }
    for period in periods:
        cur = gold.filter(F.col("split") == period)
        psis = compute_psi(ref, cur, numeric, categorical)
        score_psi = compute_psi(ref_scores, scores.filter(F.col("split") == period), ["p_default"], [])["p_default"]
        report["periods"][period] = {"rows": cur.count(), **summarize(psis, score_psi, warn, alert)}

    Path(cfg["paths"]["artifacts"]).mkdir(parents=True, exist_ok=True)
    Path(cfg["paths"]["artifacts"], "drift_report.json").write_text(json.dumps(report, indent=2))

    if d.get("fail_on_alert", False):
        bad = [p for p, v in report["periods"].items() if v["status"] == "alert"]
        if bad:
            raise DriftAlertError(f"PSI alert (>= {alert}) in period(s): {bad}")
    return {
        p: {k: v[k] for k in ("rows", "status", "score_psi", "max_feature_psi", "features_alert")}
        for p, v in report["periods"].items()
    }
