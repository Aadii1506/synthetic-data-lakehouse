"""DAG 04: Great Expectations + statistical quality validation."""

from __future__ import annotations

from datetime import datetime, timedelta

import path_setup  # noqa: F401

from airflow import DAG
from airflow.operators.python import PythonOperator

from pipeline.config import settings
from pipeline.quality_runner import run_ge_checkpoint, validate_silver_layer
from pipeline.synthetic_gen import compute_column_stats
from quality.custom_checks.statistical_checks import StatisticalQualityChecker

DEFAULT_ARGS = {
    "owner": "data-engineering",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}


def _validate_silver(**context):
    return validate_silver_layer(context["ds"])


def _validate_gold(**context):
    import pandas as pd

    path = settings.gold_customer_360_path
    if not path.exists():
        raise FileNotFoundError(f"Gold dataset missing: {path}")
    df = pd.read_parquet(path)
    return run_ge_checkpoint(df, "customer_360")


def _statistical_baseline(**context):
    """Store gold-layer stats as baseline for synthetic comparison."""
    import pandas as pd

    df = pd.read_parquet(settings.gold_customer_360_path)
    stats = compute_column_stats(df)
    context["ti"].xcom_push(key="gold_baseline_stats", value=stats)
    checker = StatisticalQualityChecker()
    # Self-check: sample split sanity (same data — expect pass)
    half = len(df) // 2
    summary = checker.run_full_comparison(df.iloc[:half], df.iloc[half:])
    return {"baseline_stats": stats, "sanity_check": summary}


with DAG(
    dag_id="04_quality_validation",
    default_args=DEFAULT_ARGS,
    schedule_interval="0 5 * * *",
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["quality", "great-expectations"],
    doc_md="""
    ## Quality Validation
    Validates silver tables and gold customer_360 before synthetic generation.
    """,
) as dag:
    validate_silver = PythonOperator(
        task_id="validate_silver_tables",
        python_callable=_validate_silver,
    )
    validate_gold = PythonOperator(
        task_id="validate_gold_customer_360",
        python_callable=_validate_gold,
    )
    baseline = PythonOperator(
        task_id="capture_gold_baseline",
        python_callable=_statistical_baseline,
    )

    validate_silver >> validate_gold >> baseline
