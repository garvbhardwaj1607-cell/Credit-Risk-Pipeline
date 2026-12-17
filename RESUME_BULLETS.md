# Resume bullets (every number below comes from a run recorded in README.md)

**Credit Risk Pipeline | PySpark, XGBoost, Airflow, MLflow, Docker, GitHub Actions**

- Built a config-driven PySpark medallion lakehouse (bronze/silver/gold) for loan-default modelling, running unchanged on German Credit and the 151-column Lending Club schema; a blocking data-quality gate (73 single-pass checks) stops the Airflow DAG on bad data.
- Prevented target leakage by construction: a ~40-column post-origination blocklist that raises at feature selection, a time-based out-of-time split, and exclusion of right-censored and unresolved loans; unit-tested on the real config.
- Trained logistic-regression and XGBoost-on-Spark models tracked in MLflow with champion selection on validation only; German Credit test AUC 0.797 / KS 0.467 on a 143-row test set.
- Added Platt calibration (German Credit ECE 0.106 to 0.054) and PSI-based drift monitoring on features and scores with warn/alert thresholds, orchestrated as a 7-task Airflow DAG (verified with `airflow dags test`).
- Benchmarked ingestion-to-features on 2M synthetic rows (about 105 s across bronze, silver, quality, gold on a 2-core machine); 22 Spark unit tests, ruff, CI workflow.

Add after the full Lending Club run: rows processed, out-of-time test AUC/KS. Do not claim these before then.
