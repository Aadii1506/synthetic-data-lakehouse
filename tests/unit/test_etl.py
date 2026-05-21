"""Unit tests for local ETL pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.config import settings  # noqa: E402
from pipeline.etl_local import build_gold, load_bronze, load_silver  # noqa: E402
from pipeline.ingestion import validate_landing  # noqa: E402


@pytest.fixture
def run_date(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "landing_dir", tmp_path / "data" / "landing")
    monkeypatch.setattr(settings, "bronze_dir", tmp_path / "data" / "bronze")
    monkeypatch.setattr(settings, "silver_dir", tmp_path / "data" / "silver")
    monkeypatch.setattr(settings, "gold_dir", tmp_path / "data" / "gold")
    date = "2024-06-01"
    for table in settings.tables:
        path = settings.landing_dir / table / date / f"{table}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        if table == "customers":
            pd.DataFrame(
                {
                    "customer_id": ["C1"],
                    "first_name": ["Ann"],
                    "last_name": ["Lee"],
                    "email": ["ann@x.com"],
                    "date_of_birth": ["1990-01-01"],
                    "country": ["USA"],
                    "city": ["NYC"],
                    "registration_date": ["2020-01-01"],
                    "updated_at": ["2024-06-01"],
                }
            ).to_parquet(path, index=False)
        elif table == "orders":
            pd.DataFrame(
                {
                    "order_id": ["O1"],
                    "customer_id": ["C1"],
                    "order_date": ["2024-01-01"],
                    "order_total": [100.0],
                    "product_category": ["Electronics"],
                }
            ).to_parquet(path, index=False)
        elif table == "transactions":
            pd.DataFrame(
                {
                    "transaction_id": ["T1"],
                    "customer_id": ["C1"],
                    "order_id": ["O1"],
                    "transaction_date": ["2024-01-01 10:00:00"],
                    "amount": [100.0],
                }
            ).to_parquet(path, index=False)
        else:
            pd.DataFrame(
                {"product_id": ["P1"], "name": ["Item"], "category": ["Electronics"], "price": [10.0]}
            ).to_parquet(path, index=False)
    return date


def test_bronze_silver_gold(run_date):
    extraction = {
        "extraction_date": run_date,
        "tables": {
            t: {"path": str(settings.landing_dir / t / run_date / f"{t}.parquet"), "row_count": 1}
            for t in settings.tables
        },
    }
    validate_landing(extraction)
    load_bronze(run_date)
    load_silver(run_date)
    gold = build_gold(run_date)
    assert len(gold) >= 1
    assert (settings.gold_dir / "customer_360" / "latest.parquet").exists()
