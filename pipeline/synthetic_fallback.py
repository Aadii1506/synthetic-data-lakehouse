"""Fallback synthetic generator when SDV/CTGAN (PyTorch) is unavailable."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def generate_bootstrap_synthetic(real_df: pd.DataFrame, num_rows: int) -> pd.DataFrame:
    """Bootstrap resample with light noise on numeric columns (no SDV dependency)."""
    sampled = real_df.sample(n=num_rows, replace=True).reset_index(drop=True)
    for col in sampled.select_dtypes(include="number").columns:
        std = real_df[col].std()
        if std and not np.isnan(std):
            sampled[col] = sampled[col] + np.random.normal(0, std * 0.05, size=len(sampled))
    return sampled


def evaluate_bootstrap(real_df: pd.DataFrame, synthetic_df: pd.DataFrame) -> dict[str, Any]:
    """Statistical-only evaluation when SDV cannot load."""
    from quality.custom_checks.statistical_checks import StatisticalQualityChecker

    checker = StatisticalQualityChecker()
    stat_summary = checker.run_full_comparison(real_df, synthetic_df)
    pass_rate = stat_summary.get("pass_rate", 0) / 100.0
    return {
        "sdv_quality_score": pass_rate,
        "sdv_diagnostic": "SDV unavailable — statistical checks only",
        "statistical_summary": stat_summary,
        "passed": stat_summary.get("overall_assessment") == "PASS",
        "mode": "bootstrap_fallback",
    }
