"""Silver-layer transformation DAG."""

from datetime import datetime

from airflow import DAG
from airflow.operators.empty import EmptyOperator

with DAG(
    dag_id="transformation",
    start_date=datetime(2024, 1, 1),
    schedule=None,
    catchup=False,
    tags=["transformation", "silver"],
) as dag:
    start = EmptyOperator(task_id="start")
    end = EmptyOperator(task_id="end")
    start >> end
