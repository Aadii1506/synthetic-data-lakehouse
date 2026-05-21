# databricks/notebooks/03_gold_aggregation.py

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F


class GoldAggregation:
    """
    Gold Layer: Business-ready aggregations and metrics
    Optimized for analytics and ML consumption
    """
    
    def __init__(self, spark: SparkSession):
        self.spark = spark
        self.GOLD_PATH = "/mnt/datalake/gold"
    
    def build_customer_360(self):
        """
        Comprehensive customer profile combining all data
        Primary dataset for synthetic data generation
        """
        customer_360 = self.spark.sql("""
            WITH customer_base AS (
                SELECT 
                    c.customer_id,
                    c.full_name,
                    c.email_masked AS email,
                    c.age,
                    c.age_group,
                    c.country,
                    c.city,
                    c.registration_date,
                    c.dq_passed
                FROM silver.customers c
                WHERE c.dq_passed = true
            ),
            
            order_metrics AS (
                SELECT
                    customer_id,
                    COUNT(DISTINCT order_id) AS total_orders,
                    SUM(order_total) AS lifetime_value,
                    AVG(order_total) AS avg_order_value,
                    MIN(order_date) AS first_order_date,
                    MAX(order_date) AS last_order_date,
                    DATEDIFF(MAX(order_date), MIN(order_date)) AS customer_tenure_days,
                    COUNT(DISTINCT product_category) AS categories_purchased
                FROM silver.orders
                GROUP BY customer_id
            ),
            
            transaction_metrics AS (
                SELECT
                    customer_id,
                    COUNT(*) AS total_transactions,
                    SUM(CASE WHEN amount > 0 THEN 1 ELSE 0 END) AS successful_transactions,
                    AVG(amount) AS avg_transaction_amount,
                    STDDEV(amount) AS std_transaction_amount,
                    MAX(amount) AS max_transaction_amount,
                    SUM(CASE WHEN is_weekend THEN 1 ELSE 0 END) AS weekend_transactions
                FROM silver.transactions
                GROUP BY customer_id
            ),
            
            rfm_scores AS (
                SELECT
                    customer_id,
                    -- Recency (days since last order)
                    DATEDIFF(CURRENT_DATE(), last_order_date) AS recency_days,
                    -- Frequency
                    total_orders AS frequency,
                    -- Monetary
                    lifetime_value AS monetary,
                    -- RFM Segments
                    NTILE(5) OVER (ORDER BY DATEDIFF(CURRENT_DATE(), last_order_date) DESC) AS r_score,
                    NTILE(5) OVER (ORDER BY total_orders) AS f_score,
                    NTILE(5) OVER (ORDER BY lifetime_value) AS m_score
                FROM order_metrics
            )
            
            SELECT
                cb.*,
                om.total_orders,
                om.lifetime_value,
                om.avg_order_value,
                om.first_order_date,
                om.last_order_date,
                om.customer_tenure_days,
                om.categories_purchased,
                tm.total_transactions,
                tm.avg_transaction_amount,
                tm.std_transaction_amount,
                tm.max_transaction_amount,
                tm.weekend_transactions,
                rfm.recency_days,
                rfm.r_score,
                rfm.f_score,
                rfm.m_score,
                (rfm.r_score + rfm.f_score + rfm.m_score) AS rfm_total_score,
                CASE 
                    WHEN (rfm.r_score + rfm.f_score + rfm.m_score) >= 13 THEN 'Champions'
                    WHEN rfm.r_score >= 4 AND rfm.f_score >= 4 THEN 'Loyal Customers'
                    WHEN rfm.r_score >= 4 AND rfm.f_score <= 2 THEN 'New Customers'
                    WHEN rfm.r_score <= 2 AND rfm.f_score >= 4 THEN 'At Risk'
                    WHEN rfm.r_score <= 2 THEN 'Churned'
                    ELSE 'Regular'
                END AS customer_segment,
                CURRENT_TIMESTAMP() AS _gold_timestamp
            FROM customer_base cb
            LEFT JOIN order_metrics om ON cb.customer_id = om.customer_id
            LEFT JOIN transaction_metrics tm ON cb.customer_id = tm.customer_id
            LEFT JOIN rfm_scores rfm ON cb.customer_id = rfm.customer_id
        """)
        
        # Write to Gold with ZORDER optimization
        customer_360.write.format("delta").mode("overwrite").save(
            f"{self.GOLD_PATH}/customer_360"
        )
        
        # Optimize for common query patterns
        self.spark.sql(f"""
            OPTIMIZE delta.`{self.GOLD_PATH}/customer_360`
            ZORDER BY (customer_segment, age_group, country)
        """)
        
        print(f"Customer 360 built: {customer_360.count()} customers")
        return customer_360
    
    def build_daily_metrics(self):
        """Daily business KPI aggregations"""
        daily_metrics = self.spark.sql("""
            SELECT
                DATE(transaction_date) AS metric_date,
                COUNT(DISTINCT customer_id) AS active_customers,
                COUNT(*) AS total_transactions,
                SUM(amount) AS gross_revenue,
                AVG(amount) AS avg_transaction_value,
                COUNT(DISTINCT order_id) AS total_orders,
                SUM(CASE WHEN is_weekend THEN amount ELSE 0 END) / SUM(amount) AS weekend_revenue_pct
            FROM silver.transactions
            GROUP BY DATE(transaction_date)
            ORDER BY metric_date
        """)
        
        daily_metrics.write.format("delta").mode("overwrite").save(
            f"{self.GOLD_PATH}/daily_metrics"
        )
        
        return daily_metrics
    
    def run(self):
        self.build_customer_360()
        self.build_daily_metrics()
        print("Gold layer complete!")


spark = SparkSession.builder.appName("GoldAggregation").getOrCreate()
GoldAggregation(spark).run()