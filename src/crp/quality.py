"""Small data-quality framework (Great-Expectations style). All checks evaluate in ONE Spark pass."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F


class DataQualityError(RuntimeError):
    pass


@dataclass
class CheckResult:
    name: str
    passed: bool
    severity: str
    detail: str


class Suite:
    def __init__(self, name: str):
        self.name = name
        self._exprs: dict[str, Column] = {}
        self._rules: list[tuple[str, str, Callable[[dict], tuple[bool, str]]]] = []

    def _agg(self, key: str, expr: Column) -> str:
        self._exprs.setdefault(key, expr.alias(key))
        return key

    def expect_min_rows(self, n: int, severity: str = "error") -> "Suite":
        k = self._agg("_rows", F.count(F.lit(1)))
        self._rules.append((f"min_rows>={n}", severity, lambda r: (r[k] >= n, f"rows={r[k]}")))
        return self

    def expect_not_null(self, cols: list[str], severity: str = "error") -> "Suite":
        for c in cols:
            k = self._agg(f"_nulls_{c}", F.sum(F.col(c).isNull().cast("int")))
            self._rules.append((f"not_null({c})", severity, lambda r, k=k: ((r[k] or 0) == 0, f"nulls={r[k] or 0}")))
        return self

    def expect_not_all_null(self, cols: list[str], severity: str = "error") -> "Suite":
        for c in cols:
            k = self._agg(f"_nonnull_{c}", F.count(F.col(c)))  # count() ignores nulls
            self._rules.append(
                (f"not_all_null({c})", severity, lambda r, k=k: ((r[k] or 0) > 0, f"non_null={r[k] or 0}"))
            )
        return self

    def expect_between(self, col: str, lo: float, hi: float, severity: str = "error") -> "Suite":
        k = self._agg(f"_oob_{col}", F.sum(((F.col(col) < lo) | (F.col(col) > hi)).cast("int")))
        self._rules.append(
            (f"between({col},{lo},{hi})", severity, lambda r: ((r[k] or 0) == 0, f"out_of_range={r[k] or 0}"))
        )
        return self

    def expect_unique(self, col: str, severity: str = "error") -> "Suite":
        rows = self._agg("_rows", F.count(F.lit(1)))
        k = self._agg(f"_distinct_{col}", F.countDistinct(col))
        self._rules.append(
            (f"unique({col})", severity, lambda r: (r[k] == r[rows], f"rows={r[rows]}, distinct={r[k]}"))
        )
        return self

    def expect_mean_between(self, col: str, lo: float, hi: float, severity: str = "error") -> "Suite":
        k = self._agg(f"_mean_{col}", F.avg(F.col(col).cast("double")))
        self._rules.append(
            (
                f"mean({col}) in [{lo},{hi}]",
                severity,
                lambda r: (r[k] is not None and lo <= r[k] <= hi, f"mean={r[k]}"),
            )
        )
        return self

    def expect_in_set(self, col: str, allowed: list[Any], severity: str = "error") -> "Suite":
        k = self._agg(f"_notin_{col}", F.sum((~F.col(col).isin(allowed)).cast("int")))
        self._rules.append((f"in_set({col})", severity, lambda r: ((r[k] or 0) == 0, f"violations={r[k] or 0}")))
        return self

    def run(self, df: DataFrame) -> list[CheckResult]:
        row = df.agg(*self._exprs.values()).first().asDict()
        results = []
        for name, severity, fn in self._rules:
            ok, detail = fn(row)
            results.append(CheckResult(name, bool(ok), severity, detail))
        return results


def enforce(results: list[CheckResult], report_path: str | None = None) -> None:
    if report_path:
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        Path(report_path).write_text(json.dumps([asdict(r) for r in results], indent=2))
    failed = [r for r in results if not r.passed and r.severity == "error"]
    if failed:
        msg = "; ".join(f"{r.name} ({r.detail})" for r in failed)
        raise DataQualityError(f"{len(failed)} blocking data-quality check(s) failed: {msg}")


def silver_suite(cfg: dict[str, Any]) -> Suite:
    from .silver import required_numeric

    q, ds = cfg["quality"], cfg["dataset"]
    s = Suite("silver")
    s.expect_min_rows(q["min_rows"])
    not_null = ["application_id", "default_flag", *required_numeric(ds), *q.get("not_null_extra", [])]
    if q.get("categorical_not_null", False):
        not_null += ds["categorical"]
    s.expect_not_null(list(dict.fromkeys(not_null)))
    # An all-null numeric column would make median imputation fail (or silently fit on nothing).
    s.expect_not_all_null(ds["numeric"])
    s.expect_unique("application_id")
    s.expect_in_set("default_flag", [0, 1])
    for col, (lo, hi, severity) in q.get("ranges", {}).items():
        s.expect_between(col, lo, hi, severity=severity)
    s.expect_mean_between("default_flag", q["default_rate_min"], q["default_rate_max"])
    return s


def run_quality(spark, cfg: dict[str, Any], layer: str = "silver") -> list[CheckResult]:
    from .config import layer_path

    df = spark.read.parquet(layer_path(cfg, layer))
    results = silver_suite(cfg).run(df)

    # Reject-rate gate: too many unparseable rows means upstream schema drift.
    n_good = df.count()
    n_rej = spark.read.parquet(layer_path(cfg, "silver_rejects")).count()
    frac = n_rej / max(n_good + n_rej, 1)
    results.append(
        CheckResult(
            "reject_fraction",
            frac <= cfg["quality"]["max_reject_fraction"],
            "error",
            f"rejected={n_rej}, fraction={frac:.4f}",
        )
    )
    enforce(results, str(Path(cfg["paths"]["artifacts"]) / "dq_report.json"))
    return results
