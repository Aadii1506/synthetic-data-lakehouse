"""Extract data from PostgreSQL source into the landing zone."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

import pandas as pd
import psycopg2

from pipeline.config import settings

logger = logging.getLogger(__name__)


def extract_tables(extraction_date: str | None = None) -> dict[str, Any]:
    """Extract all source tables to parquet in the landing zone."""
    settings.ensure_dirs()
    extraction_date = extraction_date or datetime.utcnow().strftime("%Y-%m-%d")
    extracted: dict[str, Any] = {}

    conn = psycopg2.connect(**settings.source_db_dsn)
    try:
        for table in settings.tables:
            df = pd.read_sql(f"SELECT * FROM {table}", conn)
            output_path = settings.landing_dir / table / extraction_date / f"{table}.parquet"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(output_path, index=False)
            extracted[table] = {
                "row_count": len(df),
                "columns": list(df.columns),
                "path": str(output_path),
            }
            logger.info("Extracted %s rows from %s", len(df), table)
    finally:
        conn.close()

    return {"extraction_date": extraction_date, "tables": extracted}


def validate_landing(extraction_info: dict[str, Any]) -> dict[str, Any]:
    """Validate raw landing files before bronze load."""
    validation_results: dict[str, Any] = {}

    for table, info in extraction_info["tables"].items():
        df = pd.read_parquet(info["path"])
        result: dict[str, Any] = {
            "table": table,
            "row_count": len(df),
            "null_percentage": (df.isnull().sum() / max(len(df), 1) * 100).to_dict(),
            "duplicate_count": int(df.duplicated().sum()),
            "passed": True,
            "issues": [],
        }
        if len(df) == 0:
            result["passed"] = False
            result["issues"].append("Empty table detected")
        if len(df) > 0 and df.duplicated().sum() / len(df) > 0.1:
            result["issues"].append(f"High duplicate rate: {df.duplicated().sum()}")
        validation_results[table] = result

    failed = [t for t, r in validation_results.items() if not r["passed"]]
    if failed:
        raise ValueError(f"Validation failed for tables: {failed}")

    return validation_results
