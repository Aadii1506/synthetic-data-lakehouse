"""DAG 01: Fetch real data → landing → validate → optional Databricks bronze."""

from __future__ import annotations

from datetime import datetime, timedelta

import path_setup  # noqa: F401

from airflow import DAG
from airflow.models import Variable
from airflow.operators.python import PythonOperator
from airflow.providers.databricks.operators.databricks import DatabricksRunNowOperator

from pipeline.config import settings
from pipeline.data_sources.fetch import fetch_and_stage
from pipeline.ingestion import validate_landing

DEFAULT_ARGS = {
    "owner": "data-engineering",
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}


def _fetch_real_data(**context):
    """Pull from Kaggle/OpenAPI (or refresh Postgres) into landing."""
    info = fetch_and_stage(
        extraction_date=context["ds"],
        source=settings.data_source,
        load_postgres=settings.load_postgres_after_fetch,
    )
    validate_landing(info)
    context["ti"].xcom_push(key="extraction_info", value=info)
    return info


def _validate(**context):
    info = context["ti"].xcom_pull(key="extraction_info", task_ids="fetch_real_data")
    return validate_landing(info)


with DAG(
    dag_id="01_data_ingestion",
    default_args=DEFAULT_ARGS,
    schedule_interval="0 2 * * *",
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["ingestion", "bronze", "ecommerce", "kaggle", "openapi"],
    doc_md="""
    ## Data Ingestion (real data)
    1. **fetch_real_data** — Kaggle or OpenAPI → landing (+ Postgres)
    2. **validate_raw_data**
    3. Optional Databricks bronze job
    """,
) as dag:
    fetch_task = PythonOperator(
        task_id="fetch_real_data",
        python_callable=_fetch_real_data,
    )

    validate_task = PythonOperator(
        task_id="validate_raw_data",
        python_callable=_validate,
    )

    fetch_task >> validate_task

    job_id = settings.databricks_bronze_job_id
    try:
        job_id = Variable.get("databricks_bronze_job_id") or job_id
    except Exception:
        pass

    if job_id:
        load_bronze = DatabricksRunNowOperator(
            task_id="load_to_bronze_layer",
            databricks_conn_id="databricks_default",
            job_id=job_id,
            notebook_params={
                "extraction_date": "{{ ds }}",
                "landing_path": str(settings.landing_dir),
            },
        )
        validate_task >> load_bronze
