# Databricks notebook source
# MAGIC %md
# MAGIC # Synthetic generation (Gold → SDV output on DBFS)

# COMMAND ----------

dbutils.widgets.text("run_date", "")
RUN_DATE = dbutils.widgets.get("run_date") or "manual"

# COMMAND ----------

# MAGIC %pip install sdv==1.9.0 copulas==0.9.2 ctgan==0.8.0

# COMMAND ----------

import pandas as pd
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
GOLD_PATH = "/mnt/datalake/gold/customer_360"
OUTPUT_PATH = f"/mnt/datalake/synthetic/customers/{RUN_DATE}"

# Export gold customer_360 to pandas for SDV (driver-bound for moderate size)
gold_df = spark.read.format("delta").load(GOLD_PATH).toPandas()

from sdv.metadata import SingleTableMetadata
from sdv.single_table import GaussianCopulaSynthesizer

metadata = SingleTableMetadata()
metadata.detect_from_dataframe(gold_df)
if "customer_id" in gold_df.columns:
    metadata.set_primary_key("customer_id")

synthesizer = GaussianCopulaSynthesizer(metadata)
synthesizer.fit(gold_df)
synthetic_df = synthesizer.sample(num_rows=len(gold_df) * 2)

# Write back to Delta
synthetic_spark = spark.createDataFrame(synthetic_df)
synthetic_spark.write.format("delta").mode("overwrite").save(OUTPUT_PATH)

print(f"Wrote {synthetic_df.shape[0]} synthetic rows to {OUTPUT_PATH}")
