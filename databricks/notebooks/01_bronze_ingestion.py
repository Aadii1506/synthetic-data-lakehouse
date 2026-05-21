# databricks/notebooks/01_bronze_ingestion.py
# Databricks Notebook - Bronze Layer
# ===================================

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import *
from delta.tables import DeltaTable
import logging

# Notebook parameters (passed from Airflow)
dbutils.widgets.text("extraction_date", "")
dbutils.widgets.text("landing_path", "/tmp/landing")

EXTRACTION_DATE = dbutils.widgets.get("extraction_date")
LANDING_PATH = dbutils.widgets.get("landing_path")
BRONZE_PATH = "/mnt/datalake/bronze"

logger = logging.getLogger(__name__)


class BronzeIngestion:
    """
    Bronze layer: Raw data ingestion with minimal transformation
    Implements Delta Lake with schema evolution
    """
    
    def __init__(self, spark: SparkSession):
        self.spark = spark
        self.tables = ["customers", "orders", "products", "transactions"]
    
    def _add_metadata_columns(self, df, source_table: str):
        """Add audit columns to every raw table"""
        return df.withColumn(
            "_ingestion_timestamp", F.current_timestamp()
        ).withColumn(
            "_ingestion_date", F.lit(EXTRACTION_DATE)
        ).withColumn(
            "_source_system", F.lit("ecommerce_postgresql")
        ).withColumn(
            "_source_table", F.lit(source_table)
        ).withColumn(
            "_pipeline_version", F.lit("1.0.0")
        ).withColumn(
            "_record_hash", F.md5(F.concat_ws("|", *[F.col(c) for c in df.columns]))
        )
    
    def ingest_table(self, table_name: str):
        """
        Ingest single table to Bronze Delta table
        Uses merge for idempotent loads (upsert pattern)
        """
        source_path = f"{LANDING_PATH}/{table_name}/{EXTRACTION_DATE}/{table_name}.parquet"
        target_path = f"{BRONZE_PATH}/{table_name}"
        
        print(f"Ingesting {table_name}...")
        
        # Read from landing zone
        raw_df = self.spark.read.parquet(source_path)
        
        # Add metadata
        enriched_df = self._add_metadata_columns(raw_df, table_name)
        
        # Check if Delta table exists
        if DeltaTable.isDeltaTable(self.spark, target_path):
            delta_table = DeltaTable.forPath(self.spark, target_path)
            
            # Upsert - merge on record hash to avoid duplicates
            delta_table.alias("existing").merge(
                enriched_df.alias("incoming"),
                "existing._record_hash = incoming._record_hash AND "
                "existing._ingestion_date = incoming._ingestion_date"
            ).whenNotMatchedInsertAll().execute()
            
            print(f"Merged {table_name} to Bronze Delta table")
        else:
            # First load - create Delta table
            enriched_df.write.format("delta").partitionBy(
                "_ingestion_date"
            ).mode("overwrite").save(target_path)
            
            print(f"Created Bronze Delta table for {table_name}")
        
        # Register in Unity Catalog / Hive Metastore
        self.spark.sql(f"""
            CREATE TABLE IF NOT EXISTS bronze.{table_name}
            USING DELTA
            LOCATION '{target_path}'
        """)
        
        # Return stats
        count = self.spark.read.format("delta").load(target_path).count()
        print(f"Bronze {table_name}: {count} total rows")
        return count
    
    def run_quality_checks(self, table_name: str) -> dict:
        """Basic data quality checks on Bronze layer"""
        df = self.spark.sql(f"SELECT * FROM bronze.{table_name} WHERE _ingestion_date = '{EXTRACTION_DATE}'")
        
        total_count = df.count()
        null_counts = {
            col: df.filter(F.col(col).isNull()).count()
            for col in df.columns 
            if not col.startswith("_")
        }
        
        return {
            "table": table_name,
            "total_count": total_count,
            "null_counts": null_counts,
            "ingestion_date": EXTRACTION_DATE
        }
    
    def run(self):
        """Main execution"""
        results = {}
        for table in self.tables:
            try:
                count = self.ingest_table(table)
                qc = self.run_quality_checks(table)
                results[table] = {"count": count, "qc": qc, "status": "success"}
            except Exception as e:
                results[table] = {"status": "failed", "error": str(e)}
                logger.error(f"Failed to ingest {table}: {e}")
        
        return results


# Execute
spark = SparkSession.builder.appName("BronzeIngestion").getOrCreate()
spark.conf.set("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
spark.conf.set("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")

ingestion = BronzeIngestion(spark)
results = ingestion.run()

print("=== BRONZE INGESTION RESULTS ===")
for table, result in results.items():
    print(f"{table}: {result}")

dbutils.notebook.exit(str(results))