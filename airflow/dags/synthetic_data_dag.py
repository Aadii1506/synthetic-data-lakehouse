"""Synthetic data generation DAG."""

from datetime import datetime

from airflow import DAG
from airflow.operators.empty import EmptyOperator

with DAG(
    dag_id="synthetic_data",
    start_date=datetime(2024, 1, 1),
    schedule=None,
    catchup=False,
    tags=["synthetic"],
) as dag:
    start = EmptyOperator(task_id="start")
    end = EmptyOperator(task_id="end")
    start >> end
