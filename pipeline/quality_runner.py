"""Great Expectations and custom quality validation."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from pipeline.config import settings

logger = logging.getLogger(__name__)


def run_ge_checkpoint(df: pd.DataFrame, table_name: str) -> dict[str, Any]:
    """Run lightweight GE-style expectations (works without full GE project init)."""
    results: list[dict[str, Any]] = []

    def expect(condition: bool, name: str, meta: dict | None = None) -> None:
        results.append({
            "expectation": name,
            "success": bool(condition),
            "meta": meta or {},
        })

    expect(len(df) > 0, "table_not_empty", {"row_count": len(df)})

    id_col = {
        "customers": "customer_id",
        "orders": "order_id",
        "products": "product_id",
        "transactions": "transaction_id",
    }.get(table_name)

    if id_col and id_col in df.columns:
        expect(df[id_col].notna().all(), f"{id_col}_not_null")
        dup_rate = float(df[id_col].duplicated().mean())
        expect(dup_rate < 0.05, f"{id_col}_mostly_unique", {"dup_rate": dup_rate})

    if "email" in df.columns:
        valid = float(df["email"].astype(str).str.contains("@", na=False).mean())
        expect(valid > 0.9, "email_mostly_valid", {"valid_rate": valid})

    passed = all(r["success"] for r in results)
    report = {
        "table": table_name,
        "passed": passed,
        "expectations": results,
        "row_count": len(df),
    }
    out = settings.reports_dir / f"ge_{table_name}.json"
    settings.ensure_dirs()
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    return report


def validate_silver_layer(extraction_date: str) -> dict[str, Any]:
    """Validate all silver tables for a processing date."""
    reports = {}
    for table in settings.tables:
        path = settings.silver_dir / table / f"{extraction_date}.parquet"
        if path.exists():
            reports[table] = run_ge_checkpoint(pd.read_parquet(path), table)
    failed = [t for t, r in reports.items() if not r["passed"]]
    if failed:
        raise ValueError(f"Silver quality failed for: {failed}")
    return reports
