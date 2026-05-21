"""Evaluate synthetic data quality vs real data."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from pipeline.synthetic_gen import build_metadata, evaluate_synthetic as _evaluate


def evaluate_synthetic(
    real_path: str,
    synthetic_path: str,
    run_date: str = "manual",
    output_dir: str | None = None,
) -> dict:
    """Run SDV + statistical evaluation and return report dict."""
    real_df = pd.read_parquet(real_path)
    synthetic_df = pd.read_parquet(synthetic_path)
    report = _evaluate(real_df, synthetic_df, run_date)
    if output_dir:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        with open(Path(output_dir) / "evaluation_report.json", "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, default=str)
    return report


def compare_distributions(real_path: str, synthetic_path: str) -> dict:
    """Quick metadata summary without full SDV run."""
    real_df = pd.read_parquet(real_path)
    synthetic_df = pd.read_parquet(synthetic_path)
    metadata = build_metadata(real_df)
    return {
        "real_columns": list(real_df.columns),
        "synthetic_columns": list(synthetic_df.columns),
        "metadata_valid": metadata.validate(),
        "real_rows": len(real_df),
        "synthetic_rows": len(synthetic_df),
    }
