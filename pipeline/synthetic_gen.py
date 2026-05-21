"""SDV synthetic data training, generation, and evaluation."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from pipeline.config import settings
from pipeline.synthetic_fallback import evaluate_bootstrap, generate_bootstrap_synthetic
from quality.custom_checks.statistical_checks import StatisticalQualityChecker

logger = logging.getLogger(__name__)

SDV_AVAILABLE = True
try:
    from sdv.metadata import SingleTableMetadata
    from sdv.single_table import GaussianCopulaSynthesizer
except (OSError, ImportError) as exc:
    SDV_AVAILABLE = False
    logger.warning("SDV not available on this host (%s). Using bootstrap fallback.", exc)

CUSTOMER_TABLE_CONFIG = {
    "primary_key": "customer_id",
    "column_overrides": {
        "customer_id": {"sdtype": "id"},
        "email": {"sdtype": "email"},
        "registration_date": {"sdtype": "datetime", "datetime_format": "%Y-%m-%d"},
        "age_group": {"sdtype": "categorical"},
        "customer_segment": {"sdtype": "categorical"},
        "country": {"sdtype": "categorical"},
    },
}


def build_metadata(df: pd.DataFrame, table_config: dict | None = None):
    if not SDV_AVAILABLE:
        return None
    table_config = table_config or CUSTOMER_TABLE_CONFIG
    metadata = SingleTableMetadata()
    metadata.detect_from_dataframe(df)
    for col, config in table_config.get("column_overrides", {}).items():
        if col in df.columns:
            metadata.update_column(column_name=col, **config)
    if pk := table_config.get("primary_key"):
        if pk in df.columns:
            metadata.set_primary_key(pk)
    metadata.validate()
    return metadata


def compute_column_stats(df: pd.DataFrame) -> dict[str, Any]:
    stats: dict[str, Any] = {}
    for col in df.columns:
        stats[col] = {
            "dtype": str(df[col].dtype),
            "null_count": int(df[col].isnull().sum()),
            "null_pct": round(float(df[col].isnull().mean() * 100), 2),
            "unique_count": int(df[col].nunique()),
        }
        if pd.api.types.is_numeric_dtype(df[col]):
            stats[col].update(
                {
                    "min": float(df[col].min()),
                    "max": float(df[col].max()),
                    "mean": float(df[col].mean()),
                    "std": float(df[col].std()),
                }
            )
    return stats


def train_and_generate(
    real_df: pd.DataFrame,
    run_date: str,
    synthesizer_type: str = "gaussian_copula",
) -> dict[str, Any]:
    """Train synthesizer and write synthetic parquet + model artifact."""
    settings.ensure_dirs()
    num_rows = len(real_df) * settings.synthetic_multiplier

    if not SDV_AVAILABLE:
        synthetic_df = generate_bootstrap_synthetic(real_df, num_rows)
        mode = "bootstrap_fallback"
        model_path = None
    else:
        metadata = build_metadata(real_df)
        if synthesizer_type == "ctgan":
            from sdv.single_table import CTGANSynthesizer

            synthesizer = CTGANSynthesizer(
                metadata,
                epochs=settings.sdv_epochs,
                batch_size=min(500, max(len(real_df), 10)),
                verbose=True,
            )
        else:
            synthesizer = GaussianCopulaSynthesizer(metadata)

        logger.info("Training SDV %s...", synthesizer_type)
        synthesizer.fit(real_df)
        synthetic_df = synthesizer.sample(num_rows=num_rows)
        mode = synthesizer_type
        model_path = settings.models_dir / f"{synthesizer_type}_customers_{run_date}.pkl"
        synthesizer.save(str(model_path))

    out_dir = settings.synthetic_dir / "customers" / run_date
    out_dir.mkdir(parents=True, exist_ok=True)
    data_path = out_dir / "data.parquet"
    synthetic_df.to_parquet(data_path, index=False)

    return {
        "synthetic_path": str(data_path),
        "model_path": str(model_path) if model_path else None,
        "row_count": num_rows,
        "synthetic_stats": compute_column_stats(synthetic_df),
        "real_stats": compute_column_stats(real_df),
        "mode": mode,
    }


def evaluate_synthetic(
    real_df: pd.DataFrame,
    synthetic_df: pd.DataFrame,
    run_date: str,
) -> dict[str, Any]:
    """SDV quality + statistical checks; persist report JSON."""
    settings.ensure_dirs()

    if SDV_AVAILABLE:
        from sdv.evaluation.single_table import evaluate_quality, run_diagnostic

        metadata = build_metadata(real_df)
        quality_report = evaluate_quality(real_df, synthetic_df, metadata)
        diagnostic_report = run_diagnostic(real_df, synthetic_df, metadata)
        sdv_score = float(quality_report.get_score())
        sdv_diagnostic = str(diagnostic_report.get_results())
    else:
        fallback = evaluate_bootstrap(real_df, synthetic_df)
        sdv_score = fallback["sdv_quality_score"]
        sdv_diagnostic = fallback["sdv_diagnostic"]

    checker = StatisticalQualityChecker()
    stat_summary = checker.run_full_comparison(real_df, synthetic_df)

    if SDV_AVAILABLE:
        passed = (
            sdv_score >= settings.sdv_quality_threshold
            and stat_summary.get("overall_assessment") == "PASS"
        )
    else:
        # Bootstrap fallback: statistical pass rate is primary signal
        passed = stat_summary.get("pass_rate", 0) >= 50.0

    report = {
        "sdv_quality_score": sdv_score,
        "sdv_diagnostic": sdv_diagnostic,
        "statistical_summary": stat_summary,
        "passed": passed,
        "real_row_count": len(real_df),
        "synthetic_row_count": len(synthetic_df),
        "run_date": run_date,
        "sdv_available": SDV_AVAILABLE,
    }

    report_path = settings.reports_dir / f"validation_{run_date}.json"
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=str)

    return report
