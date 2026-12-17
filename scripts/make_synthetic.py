"""Scale the real German Credit file to N rows for PIPELINE THROUGHPUT benchmarks only.

Rows are real rows replicated with random jitter on numeric columns. Labels are copied, so any
model trained on this data is meaningless; only stage timings are reported from it.

    python scripts/make_synthetic.py --rows 2000000 --out data/synthetic/credit_2m.csv
"""

import argparse

from pyspark.sql import functions as F

from crp.spark import get_spark

p = argparse.ArgumentParser()
p.add_argument("--src", default="data/raw/german_credit.csv")
p.add_argument("--rows", type=int, default=2_000_000)
p.add_argument("--out", required=True)
a = p.parse_args()

spark = get_spark("make-synthetic")
base = spark.read.option("header", True).csv(a.src)
reps = -(-a.rows // base.count())
df = base.crossJoin(spark.range(reps).withColumnRenamed("id", "_rep")).limit(a.rows)
df = (
    df.withColumn("amount", F.round(F.col("amount").cast("double") * (0.8 + 0.4 * F.rand(1)), 0).cast("string"))
    .withColumn(
        "age",
        F.least(F.greatest(F.col("age").cast("int") + (F.rand(2) * 6 - 3).cast("int"), F.lit(19)), F.lit(75)).cast(
            "string"
        ),
    )
    .drop("_rep")
)
df.repartition(16).write.mode("overwrite").option("header", True).csv(a.out)
print("wrote", a.out)
spark.stop()
