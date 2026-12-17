import random

from crp.train import apply_platt, calibration_metrics, fit_platt


def _scored(spark, seed, n):
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        q = rng.uniform(0.02, 0.9)  # true default probability
        rows.append((float(rng.random() < q), q**2))  # model under-predicts: raw score q^2 < q
    return spark.createDataFrame(rows, "label double, p_default double")


def test_platt_fits_on_validation_and_improves_calibration_on_held_out_data(spark):
    valid, test = _scored(spark, 1, 8000), _scored(spark, 2, 8000)
    platt = fit_platt(valid)
    assert platt["a"] > 0  # monotonic: ranking (AUC, KS, bands) is unchanged
    raw = calibration_metrics(test, "p_default")
    cal = calibration_metrics(apply_platt(test, platt), "p_calibrated")
    assert cal["ece"] < raw["ece"] / 2
    assert cal["brier"] < raw["brier"]
    assert cal["ece"] < 0.05


def test_calibration_metrics_known_values(spark):
    df = spark.createDataFrame([(1.0, 1.0), (0.0, 0.0), (1.0, 0.0), (0.0, 1.0)], "label double, p_default double")
    m = calibration_metrics(df, "p_default")
    assert m["brier"] == 0.5  # two perfect, two completely wrong
