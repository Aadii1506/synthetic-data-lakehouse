# databricks/notebooks/02_silver_transformation.py
# Databricks Notebook - Silver Layer
# =====================================

dbutils.widgets.text("extraction_date", "")
EXTRACTION_DATE = dbutils.widgets.get("extraction_date")

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import *
from delta.tables import DeltaTable


class SilverTransformation:
    """
    Silver Layer: Cleaned, validated, and standardized data
    - Data type enforcement
    - Deduplication
    - PII handling
    - Business rule validation
    """
    
    def __init__(self, spark: SparkSession, processing_date: str):
        self.spark = spark
        self.processing_date = processing_date
        self.BRONZE_PATH = "/mnt/datalake/bronze"
        self.SILVER_PATH = "/mnt/datalake/silver"
    
    def transform_customers(self):
        """Clean and enrich customer data"""
        raw = self.spark.sql(f"""
            SELECT * FROM bronze.customers 
            WHERE _ingestion_date = '{self.processing_date}'
        """)
        
        transformed = (
            raw
            # Deduplication - keep latest record per customer
            .withColumn(
                "row_num",
                F.row_number().over(
                    Window.partitionBy("customer_id")
                    .orderBy(F.col("updated_at").desc())
                )
            )
            .filter(F.col("row_num") == 1)
            .drop("row_num")
            
            # Standardize name
            .withColumn("first_name", F.initcap(F.trim(F.col("first_name"))))
            .withColumn("last_name", F.initcap(F.trim(F.col("last_name"))))
            .withColumn("full_name", F.concat_ws(" ", "first_name", "last_name"))
            
            # Email standardization
            .withColumn("email", F.lower(F.trim(F.col("email"))))
            .withColumn(
                "email_valid",
                F.col("email").rlike(r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$')
            )
            
            # PII Masking for non-production environments
            .withColumn(
                "email_masked",
                F.regexp_replace("email", r'(^[^@]{3})[^@]*(@.*$)', '$1***$2')
            )
            
            # Age calculation
            .withColumn(
                "age",
                F.floor(
                    F.datediff(F.current_date(), F.to_date("date_of_birth")) / 365.25
                )
            )
            .withColumn(
                "age_group",
                F.when(F.col("age") < 25, "Gen-Z")
                 .when(F.col("age") < 40, "Millennial")
                 .when(F.col("age") < 55, "Gen-X")
                 .otherwise("Boomer+")
            )
            
            # Phone standardization
            .withColumn(
                "phone_standardized",
                F.regexp_replace(
                    F.regexp_replace("phone", r'[\s\-\(\)\.]+', ''),
                    r'^(\+?1)?(\d{10})$', '+1$2'
                )
            )
            
            # Data quality flags
            .withColumn(
                "dq_flags",
                F.array(
                    F.when(~F.col("email_valid"), F.lit("INVALID_EMAIL")).otherwise(F.lit(None)),
                    F.when(F.col("age") < 18, F.lit("UNDERAGE")).otherwise(F.lit(None)),
                    F.when(F.col("age") > 120, F.lit("INVALID_AGE")).otherwise(F.lit(None)),
                    F.when(F.col("first_name").isNull(), F.lit("MISSING_NAME")).otherwise(F.lit(None))
                )
            )
            .withColumn(
                "dq_flags",
                F.array_compact(F.col("dq_flags"))
            )
            .withColumn("dq_passed", F.size("dq_flags") == 0)
            
            # Add silver metadata
            .withColumn("_silver_timestamp", F.current_timestamp())
            .withColumn("_processing_date", F.lit(self.processing_date))
        )
        
        # Write to Silver Delta
        self._write_silver(transformed, "customers")
        
        # Quality report
        total = transformed.count()
        passed = transformed.filter("dq_passed").count()
        print(f"Customers: {total} rows, {passed} passed DQ ({passed/total*100:.1f}%)")
        
        return transformed
    
    def transform_transactions(self):
        """Transform and validate financial transactions"""
        raw = self.spark.sql(f"""
            SELECT t.*, o.customer_id, o.product_id
            FROM bronze.transactions t
            LEFT JOIN bronze.orders o ON t.order_id = o.order_id
            WHERE t._ingestion_date = '{self.processing_date}'
        """)
        
        transformed = (
            raw
            # Deduplication with business key
            .dropDuplicates(["transaction_id"])
            
            # Type enforcement
            .withColumn("amount", F.col("amount").cast(DecimalType(12, 2)))
            .withColumn("transaction_date", F.to_timestamp("transaction_date"))
            
            # Derive features
            .withColumn("transaction_hour", F.hour("transaction_date"))
            .withColumn("is_weekend", 
                F.dayofweek("transaction_date").isin([1, 7]).cast(BooleanType()))
            .withColumn(
                "amount_category",
                F.when(F.col("amount") < 50, "micro")
                 .when(F.col("amount") < 200, "small")
                 .when(F.col("amount") < 1000, "medium")
                 .when(F.col("amount") < 5000, "large")
                 .otherwise("whale")
            )
            
            # Fraud signals
            .withColumn(
                "fraud_score_signals",
                F.struct(
                    F.when(F.col("amount") > 5000, F.lit(30)).otherwise(F.lit(0)).alias("high_amount"),
                    F.when(F.col("transaction_hour").isin([0, 1, 2, 3]), F.lit(20)).otherwise(F.lit(0)).alias("odd_hours"),
                    F.when(F.col("is_weekend"), F.lit(10)).otherwise(F.lit(0)).alias("weekend")
                )
            )
            
            .withColumn("_silver_timestamp", F.current_timestamp())
        )
        
        self._write_silver(transformed, "transactions")
        return transformed
    
    def _write_silver(self, df, table_name: str):
        """Write to Silver Delta with merge"""
        target_path = f"{self.SILVER_PATH}/{table_name}"
        
        if DeltaTable.isDeltaTable(self.spark, target_path):
            delta = DeltaTable.forPath(self.spark, target_path)
            
            id_col = f"{table_name[:-1]}_id"  # customers -> customer_id
            
            delta.alias("existing").merge(
                df.alias("incoming"),
                f"existing.{id_col} = incoming.{id_col}"
            ).whenMatchedUpdateAll(
            ).whenNotMatchedInsertAll(
            ).execute()
        else:
            df.write.format("delta").partitionBy(
                "_processing_date"
            ).mode("overwrite").save(target_path)
            
            self.spark.sql(f"""
                CREATE TABLE IF NOT EXISTS silver.{table_name}
                USING DELTA LOCATION '{target_path}'
            """)
        
        print(f"Written to silver.{table_name}")
    
    def run(self):
        self.transform_customers()
        self.transform_transactions()
        print("Silver transformation complete!")


# Main
spark = SparkSession.builder.appName("SilverTransformation").getOrCreate()
transformer = SilverTransformation(spark, EXTRACTION_DATE)
transformer.run()