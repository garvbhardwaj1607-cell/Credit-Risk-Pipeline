# Credit Risk Pipeline: Spark lakehouse, data quality gates, XGBoost on Spark, Airflow

A batch ML pipeline that predicts loan default. It is built the way current data/ML-engineering
listings describe the job: Spark, a medallion lakehouse, orchestration, data-quality enforcement,
experiment tracking, reproducible containers, tests and CI.

It is config-driven and runs on two datasets through the same code: **German Credit** (1,000 rows, used
as the fast, fully reproducible demo) and **Lending Club accepted loans 2007-2018Q4** (~2.26M rows, 151
columns, the realistic one: nulls, leakage traps, open loans, time effects).

```mermaid
flowchart LR
    raw[(Raw CSV)] --> bronze[Bronze<br/>as-is + lineage]
    bronze --> silver[Silver<br/>typed, deduped]
    silver --> rejects[(rejects)]
    silver --> unres[(unresolved loans)]
    silver --> dq{Quality gate<br/>blocking checks}
    dq -->|pass| gold[Gold<br/>features + time split]
    dq -.->|fail| stop([DAG stops])
    gold --> train[Train<br/>LogReg vs XGBoost-Spark<br/>Platt calibration<br/>MLflow]
    train --> score[Score<br/>raw + calibrated PD<br/>risk bands]
    score --> drift[Drift<br/>PSI vs train]
    gold --> drift
```

## What is in it

| Area | Implementation |
|---|---|
| Processing | PySpark 4: DataFrame API, window functions, `percentile_approx`, adaptive query execution, partitioned Parquet |
| Lakehouse | Bronze (raw strings + lineage columns, append-only) / Silver (typed, standardized, deduped; **rejects** and **unresolved** tables) / Gold (features, split) |
| Data quality | Small expectations framework (`quality.py`): all checks evaluate in **one Spark pass**; `error` vs `warn` severity; JSON report; a failing gate stops downstream tasks |
| Missing data | Required vs nullable numerics; median imputation fitted on the **train split only** inside the Spark ML pipeline; `<col>__missing` indicator features |
| Leakage control | Explicit blocklist of ~40 post-origination columns (repayment, recoveries, hardship, settlement, the target). Silver never selects them and `feature_columns()` raises if a config lists one; a test asserts it on the real config |
| Validation | Out-of-time split on `issue_date` for Lending Club (hash split for German Credit); loans too recent to have mature outcomes are excluded |
| ML | Spark ML preprocessing + `xgboost.spark.SparkXGBClassifier`, logistic-regression baseline, class imbalance via `scale_pos_weight` |
| Credit-risk metrics | ROC-AUC, PR-AUC, Gini, KS, decile risk bands with observed default rate (lift table) |
| Calibration | Platt scaling fitted on the validation set, evaluated on test (Brier, expected calibration error); monotonic, so ranking metrics are unchanged. Scores table carries both `p_default` and `p_default_calibrated` |
| Drift monitoring | Population Stability Index per feature and on the score, train split as reference, every later split as a period; warn at 0.10, alert at 0.25, optional `fail_on_alert`; JSON report; runs as the last DAG task |
| MLOps | MLflow tracking (params, metrics, artifacts, models), champion chosen on the **validation** set only |
| Responsible ML | Protected attributes (German Credit) kept for audit but excluded from features by construction; per-group audit logged to MLflow |
| Orchestration | Airflow DAG, one task per stage, retries, `max_active_runs=1` |
| Engineering | YAML configs, dataset profiles, 22 Spark unit tests, ruff, GitHub Actions workflow, Dockerfile |

## Results

### German Credit (1,000 applications, 30% default): real run

Hash split of `application_id`: 70% train / 15% validation / 15% test (143 test rows).

| Model | Valid AUC | Valid KS | Test AUC | Test Gini | Test KS | Test PR-AUC |
|---|---|---|---|---|---|---|
| Logistic regression (baseline) | 0.750 | 0.432 | 0.776 | 0.553 | 0.496 | 0.574 |
| **XGBoost on Spark (champion)** | **0.795** | **0.561** | **0.797** | **0.594** | **0.467** | **0.649** |

Read these with care:
- The test set is 143 rows. A difference of a couple of AUC points is within noise, and XGBoost's test KS
  (0.467) is actually *lower* than the baseline's (0.496). It won on validation AUC, the pre-declared rule.
- Raw scores are **not calibrated** (`scale_pos_weight` inflates probabilities). Platt scaling on the
  validation set helps (table below), but it is a one-parameter-pair fit on 150 rows.
- Risk bands have 7 to 26 applicants each on the test set, so per-band rates are noisy.

Calibration on the 143 test rows (champion, Platt fitted on validation only):

| | Brier | ECE |
|---|---|---|
| Raw XGBoost score | 0.173 | 0.106 |
| Platt-calibrated | 0.156 | 0.054 |

Drift (PSI vs the train split): test period score PSI 0.206, valid 0.062; max feature PSI 0.170 and 0.118,
no feature above the 0.25 alert line. The splits are random, so these "warn" flags are small-sample noise
(143 and 150 rows), not real drift. They show the monitor runs, not that the data moved.

### Lending Club: verified on a 100,000-row sample (mechanics only)

The only Lending Club data run so far is the **first 100,000 lines of the file**, which turned out to
cover only Oct-Dec 2015. Everything below proves the pipeline works on the real schema; it is **not** a
valid out-of-time evaluation (the sample config trains on October, validates on November, tests on
December, with immature outcomes). Results on the full file are listed under "Pending" below.

| Check | Result |
|---|---|
| Rows read | 100,000 (151 columns) |
| Silver (resolved loans) | 87,892 = 70,288 Fully Paid + 17,603 Charged Off + 1 Default, matches an independent pandas count |
| Silver unresolved | 12,108 = 11,402 Current + 441 Late 31-120 + 199 In Grace + 66 Late 16-30 |
| Rejected | 0 |
| Quality gate | 73 checks, 72 passed; the one failure is a warn-level `dti` range check (8 loans with DTI above 100), reported without stopping the run |
| Features | 108 numeric (incl. missing flags) + 6 categorical; none of the lender-assigned or blocklisted columns |
| Split | train 16,133 / valid 32,756 / test 39,003 |

| Model | Valid AUC | Valid KS | Test AUC | Test Gini | Test KS |
|---|---|---|---|---|---|
| Logistic regression | 0.733 | 0.341 | 0.730 | 0.459 | 0.336 |
| XGBoost on Spark | 0.708 | 0.304 | 0.706 | 0.411 | 0.300 |

Calibration on the test month: Brier 0.1454 raw vs 0.1452 calibrated, ECE 0.018 vs 0.011 (the logistic
baseline was already close to calibrated). Drift vs the train month: score PSI 0.003 to 0.004, max feature
PSI 0.019, status ok for both periods. All three months are within one quarter, so low drift is expected.

The baseline won here. That says little: XGBoost trained on ~16k loans with settings sized for ~700k, and
the test month's outcomes are immature. A test AUC around 0.73 without Lending Club's own grade and rate is
plausible for application-time features; a leaked model would score far higher.

**Pending:** the full 2.26M-row run (`configs/lending_club.yaml`, train 2007-2014 / validate 2015 / test
2016). Fill in the table here after running it.

## Scale benchmark (synthetic, throughput only)

`scripts/make_synthetic.py` replicates real German Credit rows with random jitter on amount and age up to
2,000,000 rows (436 MB CSV). Labels are copied, so **model metrics on this data are meaningless and are not
reported**; only stage timings are. Run on a 2-core / 7 GB machine, Spark local mode:

| Stage | Result | Time |
|---|---|---|
| bronze | 2,000,000 rows ingested | 14.8 s |
| silver | 2,000,000 rows, 0 rejected | 63.1 s |
| quality | 34/34 checks passed | 9.6 s |
| gold | 1,399,849 / 299,794 / 300,357 train/valid/test | 17.9 s |

Training and scoring were not run at this size.

## Orchestration check

`airflow dags test credit_risk_pipeline` was executed on Apache Airflow 3.4.1. It was re-run with the seventh task (drift) added: all seven passed (German Credit config, about 2 minutes). On Airflow 3.0.6 the same
DAG failed inside Airflow's own task-start API call, before any pipeline code ran; use a current 3.x.

## Run it

```bash
pip install -r requirements-dev.txt
export PYTHONPATH=src MLFLOW_DISABLE_TELEMETRY=true
python -m crp.run_pipeline --config configs/german_credit.yaml --stage all     # or one stage at a time
pytest -q && ruff check src tests dags scripts
mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db                    # browse runs
```

### Lending Club (full file)

Use Linux, WSL2 or Docker. Spark writing Parquet on native Windows needs extra Hadoop setup and often fails.

```bash
# put the CSV at data/raw/accepted_2007_to_2018Q4.csv  (gitignored; ~1.6 GB)
export SPARK_DRIVER_MEMORY=6g        # ~6g on an 11-16 GB machine (XGBoost also uses memory outside the JVM); 4g if under 8 GB
python -m crp.run_pipeline --config configs/lending_club.yaml --stage all
# a quick mechanics check on a slice of the file:
python scripts/make_lc_sample.py data/raw/accepted_2007_to_2018Q4.csv data/raw/loans_sample.csv 100000   # record-aware; `head -n` can cut a multiline record
python -m crp.run_pipeline --config configs/lending_club_sample.yaml --stage all
```

`num_workers` for XGBoost (in the config) must not exceed your CPU cores. Set
`model.include_lender_assigned: true` to add grade/sub_grade/int_rate/installment and compare.

### Other

```bash
# scale benchmark
python scripts/make_synthetic.py --rows 2000000 --out data/synthetic/credit_2m
for s in bronze silver quality gold; do python -m crp.run_pipeline --config configs/synthetic_bench.yaml --stage $s; done

# Airflow: point the DAG at an interpreter that has pyspark/xgboost
CRP_PYTHON=$(which python) airflow dags test credit_risk_pipeline 2026-12-16

# Docker (never built or run in the environment this was developed in)
docker build -t credit-risk . && docker run --rm credit-risk
```

## Design decisions worth knowing

- **Leakage is blocked by construction, not by care.** Columns known only after a loan is issued
  (`total_pymnt`, `recoveries`, `last_pymnt_d`, `hardship_*`, `settlement_*`, ...) never reach silver, and
  feature selection raises if a config lists one. This is the most common way Lending Club models end up
  with a fake 0.95+ AUC.
- **Lender-assigned fields are opt-in.** `grade`, `sub_grade` and `int_rate` are Lending Club's own risk
  assessment. `installment` is computed from amount, term and rate, so excluding the rate alone would not
  hide it; the four are excluded as a group. Default off, so the model has to learn risk itself.
- **Out-of-time validation.** Train on older loans, validate and test on later ones, as a deployed credit
  model would face. Loans issued from 2017 on are right-censored (many still open at the data cutoff),
  so the resolved ones over-represent early outcomes; they are excluded from fitting and evaluation.
- **Open loans are not guessed.** "Current" and "Late" loans have no final outcome; they go to
  `silver_unresolved` rather than being labeled good or bad.
- **try_cast and try_to_timestamp in silver.** Spark 4 runs in ANSI mode, so a plain cast or date parse
  crashes the job on one bad value. A unit test caught this; bad values become null or land in
  `silver_rejects`, and a reject-rate gate fails the run on schema drift. The Lending Club file ends with
  summary text rows, which this routes to rejects.
- **Imputation without leakage.** Median fill values are learned inside the pipeline fitted on the train
  split only, and a `__missing` flag preserves the fact that a value was absent.
- **Deterministic hash split (German Credit).** `xxhash64(application_id) % 100`. Caveat: bronze generates
  ids with `monotonically_increasing_id()` when the source has none; they are unique but not stable across
  re-ingests, so a real source needs a natural key.
- **Model selection on validation only.** Test metrics are reported, never used to choose.
- **Label direction.** In German Credit `credit_risk` 0 means bad and 1 good, the reverse of the usual
  convention. It is explicit in config and covered by a test.

## Known limitations

- The full Lending Club run has not been executed yet; only a 100k-row sample has (see above).
- Spark runs in local mode. Cluster deployment (YARN/K8s/Databricks) is untested.
- Parquet, not Delta/Iceberg: no ACID merges or time travel yet.
- The Dockerfile has never been built or run.
- No streaming component and no model-serving endpoint. Drift is batch PSI only, with no alert routing.
- Fairness is only audited for German Credit; Lending Club has no protected-attribute columns here.
