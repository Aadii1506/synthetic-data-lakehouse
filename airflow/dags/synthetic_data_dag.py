"""DAG 03: SDV synthetic generation with Ollama-powered validation."""

from __future__ import annotations

from datetime import datetime, timedelta

import path_setup  # noqa: F401

from airflow import DAG
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import BranchPythonOperator, PythonOperator
from airflow.utils.trigger_rule import TriggerRule

from ollama.ollama_client import OllamaClient
from pipeline.config import settings
from pipeline.synthetic_gen import (
    compute_column_stats,
    evaluate_synthetic,
    train_and_generate,
)

DEFAULT_ARGS = {
    "owner": "data-engineering",
    "retries": 2,
    "retry_delay": timedelta(minutes=10),
}


def assess_data_readiness(**context):
    import json
    import pandas as pd

    path = settings.gold_customer_360_path
    if not path.exists():
        raise FileNotFoundError(f"Run transformation DAG first. Missing: {path}")

    df = pd.read_parquet(path)
    stats = compute_column_stats(df)
    schema = {col: str(df[col].dtype) for col in df.columns}

    client = OllamaClient(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        mock=False,
    )
    assessment = client.analyze_data_quality(stats, schema, df.head(5).to_string())
    context["ti"].xcom_push(key="quality_assessment", value=assessment)
    context["ti"].xcom_push(key="data_stats", value=stats)

    print(json.dumps(assessment, indent=2))
    if assessment.get("ready_for_synthetic_generation", False):
        return "generate_synthetic_data"
    return "send_quality_alert"


def generate_synthetic_data(**context):
    import pandas as pd

    real_df = pd.read_parquet(settings.gold_customer_360_path)
    result = train_and_generate(real_df, context["ds"])
    context["ti"].xcom_push(key="synthetic_path", value=result["synthetic_path"])
    context["ti"].xcom_push(key="synthetic_stats", value=result["synthetic_stats"])
    context["ti"].xcom_push(key="row_count", value=result["row_count"])
    return result["synthetic_path"]


def evaluate_and_validate_synthetic(**context):
    import json
    import pandas as pd

    ti = context["ti"]
    real_df = pd.read_parquet(settings.gold_customer_360_path)
    synthetic_path = ti.xcom_pull(key="synthetic_path", task_ids="generate_synthetic_data")
    synthetic_df = pd.read_parquet(synthetic_path)

    report = evaluate_synthetic(real_df, synthetic_df, context["ds"])

    client = OllamaClient(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        mock=False,
    )
    ai_validation = client.validate_synthetic_data(
        ti.xcom_pull(key="data_stats", task_ids="assess_data_readiness"),
        ti.xcom_pull(key="synthetic_stats", task_ids="generate_synthetic_data"),
        {"quality_score": report["sdv_quality_score"]},
    )

    validation_result = {
        "sdv_quality_score": report["sdv_quality_score"],
        "statistical_summary": report["statistical_summary"],
        "ai_validation": ai_validation,
        "passed": report["passed"] and ai_validation.get("approval_status") == "approved",
    }
    ti.xcom_push(key="validation_result", value=validation_result)

    if not validation_result["passed"] and not settings.ollama_mock:
        raise ValueError(
            f"Validation failed: SDV={report['sdv_quality_score']:.3f} "
            f"AI={ai_validation.get('approval_status')}"
        )
    print(json.dumps(validation_result, indent=2, default=str))
    return validation_result


def generate_data_documentation(**context):
    from ollama.ollama_client import OllamaClient

    ti = context["ti"]
    real_stats = ti.xcom_pull(key="data_stats", task_ids="assess_data_readiness")
    client = OllamaClient(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        mock=False,
    )
    schema = {col: info["dtype"] for col, info in real_stats.items()}
    doc = client.generate_data_documentation("customers_synthetic", schema, real_stats)
    doc_path = settings.reports_dir / f"customers_synthetic_{context['ds']}.md"
    settings.ensure_dirs()
    doc_path.write_text(doc, encoding="utf-8")
    return str(doc_path)


def send_quality_alert(**context):
    assessment = context["ti"].xcom_pull(
        key="quality_assessment", task_ids="assess_data_readiness"
    )
    print(
        f"QUALITY ALERT {context['ds']}: "
        f"score={assessment.get('quality_score')} "
        f"issues={len(assessment.get('issues', []))}"
    )


with DAG(
    dag_id="03_synthetic_data_generation",
    default_args=DEFAULT_ARGS,
    schedule_interval="0 6 * * 0",
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["synthetic", "sdv", "ollama"],
    doc_md="""
    ## Synthetic Data Generation
    Ollama readiness check → SDV training → SDV + statistical + AI validation → documentation.
    """,
) as dag:
    start = EmptyOperator(task_id="start")
    assess_task = BranchPythonOperator(
        task_id="assess_data_readiness",
        python_callable=assess_data_readiness,
    )
    generate_task = PythonOperator(
        task_id="generate_synthetic_data",
        python_callable=generate_synthetic_data,
    )
    evaluate_task = PythonOperator(
        task_id="evaluate_and_validate_synthetic",
        python_callable=evaluate_and_validate_synthetic,
    )
    document_task = PythonOperator(
        task_id="generate_data_documentation",
        python_callable=generate_data_documentation,
    )
    alert_task = PythonOperator(
        task_id="send_quality_alert",
        python_callable=send_quality_alert,
    )
    end = EmptyOperator(task_id="end", trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS)

    start >> assess_task
    assess_task >> generate_task >> evaluate_task >> document_task >> end
    assess_task >> alert_task >> end
