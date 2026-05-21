"""DAG 02: Bronze → Silver → Gold (local ETL or Databricks jobs)."""

from __future__ import annotations

from datetime import datetime, timedelta

import path_setup  # noqa: F401

from airflow import DAG
from airflow.models import Variable
from airflow.operators.python import PythonOperator
from airflow.providers.databricks.operators.databricks import DatabricksRunNowOperator

from pipeline.config import settings
from pipeline.etl_local import build_gold, load_bronze, load_silver

DEFAULT_ARGS = {
    "owner": "data-engineering",
    "retries": 2,
    "retry_delay": timedelta(minutes=10),
}


def _bronze_silver_gold_local(**context):
    run_date = context["ds"]
    bronze = load_bronze(run_date)
    silver = load_silver(run_date)
    gold = build_gold(run_date)
    return {
        "bronze_counts": bronze,
        "silver_counts": silver,
        "gold_rows": len(gold),
        "gold_path": str(settings.gold_customer_360_path),
    }


with DAG(
    dag_id="02_data_transformation",
    default_args=DEFAULT_ARGS,
    schedule_interval="0 4 * * *",
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["transformation", "silver", "gold"],
    doc_md="""
    ## Transformation
    Processes landing data through bronze, silver, and gold customer_360.
    Uses local pandas ETL by default; set Airflow Variables for Databricks job IDs to use cloud Spark.
    """,
) as dag:
    transform_local = PythonOperator(
        task_id="transform_bronze_silver_gold",
        python_callable=_bronze_silver_gold_local,
    )

    silver_job = settings.databricks_silver_job_id
    gold_job = settings.databricks_gold_job_id
    try:
        silver_job = Variable.get("databricks_silver_job_id") or silver_job
        gold_job = Variable.get("databricks_gold_job_id") or gold_job
    except Exception:
        pass

    if silver_job:
        silver_task = DatabricksRunNowOperator(
            task_id="databricks_silver",
            databricks_conn_id="databricks_default",
            job_id=silver_job,
            notebook_params={"extraction_date": "{{ ds }}"},
        )
        transform_local >> silver_task
        if gold_job:
            gold_task = DatabricksRunNowOperator(
                task_id="databricks_gold",
                databricks_conn_id="databricks_default",
                job_id=gold_job,
            )
            silver_task >> gold_task
