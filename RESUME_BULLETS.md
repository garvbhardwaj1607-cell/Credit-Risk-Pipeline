# Resume bullets (every number comes from a run recorded in README.md)

**Credit Risk Pipeline | PySpark, XGBoost, Airflow, MLflow, Docker, GitHub Actions**

- Built a config-driven PySpark medallion lakehouse (bronze/silver/gold) for loan-default modelling and ran the full 2.26M-row Lending Club file end to end (1.35M resolved loans) in about 6.5 minutes on a laptop in Spark local mode; a blocking data-quality gate (73 single-pass checks) stops the Airflow DAG on bad data.
- Prevented target leakage by construction: a ~40-column post-origination blocklist that raises at feature selection, an out-of-time split (train 2007-2014, validate 2015, test 2016), and exclusion of right-censored and still-open loans.
- Trained logistic-regression and XGBoost-on-Spark models tracked in MLflow with champion selection on validation only; out-of-time test AUC 0.714 / KS 0.306 on 293k 2016 loans, without Lending Club's own grade or rate as features.
- Added Platt calibration (XGBoost ECE 0.209 to 0.040 on test) and PSI drift monitoring; the monitor showed that many fields were not collected before 2013, and an ablation retraining on 2013-2014 only gave the same test AUC (0.7138) while cutting drift alerts from 63 features to 1.
- Orchestrated as a 7-task Airflow DAG (verified with `airflow dags test`), packaged in Docker (German Credit demo verified with persisted outputs), 24 Spark unit tests, ruff and a green GitHub Actions workflow.
