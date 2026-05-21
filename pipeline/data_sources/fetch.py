"""Unified fetch → landing parquet (+ optional Postgres)."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

import pandas as pd
import psycopg2
from psycopg2.extras import execute_values

from pipeline.config import settings
from pipeline.data_sources.kaggle_loader import load_from_kaggle
from pipeline.data_sources.openapi_loader import load_from_openapi

logger = logging.getLogger(__name__)


def postgres_is_available() -> bool:
    """Return True if source Postgres accepts connections."""
    try:
        conn = psycopg2.connect(**settings.source_db_dsn, connect_timeout=3)
        conn.close()
        return True
    except psycopg2.OperationalError:
        return False


def fetch_tables(source: str | None = None) -> dict[str, pd.DataFrame]:
    source = (source or settings.data_source).lower()
    if source == "kaggle":
        return load_from_kaggle(
            dataset=settings.kaggle_dataset,
            cache_dir=settings.data_dir / "raw" / "kaggle",
        )
    if source == "openapi":
        return load_from_openapi(
            user_limit=settings.openapi_user_limit,
            cart_limit=settings.openapi_cart_limit,
        )
    if source == "postgres":
        import psycopg2

        conn = psycopg2.connect(**settings.source_db_dsn)
        tables = {}
        try:
            for table in settings.tables:
                tables[table] = pd.read_sql(f"SELECT * FROM {table}", conn)
        finally:
            conn.close()
        return tables
    raise ValueError(f"Unknown DATA_SOURCE={source}. Use: kaggle, openapi, postgres")


def write_landing(tables: dict[str, pd.DataFrame], extraction_date: str) -> dict[str, Any]:
    settings.ensure_dirs()
    extracted: dict[str, Any] = {"extraction_date": extraction_date, "tables": {}}
    for table, df in tables.items():
        path = settings.landing_dir / table / extraction_date / f"{table}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False)
        extracted["tables"][table] = {
            "row_count": len(df),
            "columns": list(df.columns),
            "path": str(path),
        }
        logger.info("Landing %s: %s rows -> %s", table, len(df), path)
    return extracted


def load_tables_to_postgres(tables: dict[str, pd.DataFrame], replace: bool = True) -> None:
    """Load fetched tables into source Postgres (for Airflow ingestion DAG)."""
    conn = psycopg2.connect(**settings.source_db_dsn)
    cur = conn.cursor()
    try:
        if replace:
            for table in reversed(list(tables.keys())):
                cur.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
            conn.commit()
            # Minimal schema
            cur.execute("""
                CREATE TABLE IF NOT EXISTS customers (
                    customer_id VARCHAR(20) PRIMARY KEY,
                    first_name VARCHAR(100), last_name VARCHAR(100),
                    email VARCHAR(255), date_of_birth DATE,
                    country VARCHAR(50), city VARCHAR(100),
                    registration_date DATE, updated_at TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS products (
                    product_id VARCHAR(20) PRIMARY KEY,
                    name VARCHAR(200), category VARCHAR(100), price NUMERIC(12,2)
                );
                CREATE TABLE IF NOT EXISTS orders (
                    order_id VARCHAR(20) PRIMARY KEY,
                    customer_id VARCHAR(20), order_date DATE,
                    order_total NUMERIC(12,2), product_category VARCHAR(100)
                );
                CREATE TABLE IF NOT EXISTS transactions (
                    transaction_id VARCHAR(50) PRIMARY KEY,
                    customer_id VARCHAR(20), order_id VARCHAR(20),
                    transaction_date TIMESTAMP, amount NUMERIC(12,2)
                );
            """)
            conn.commit()

        for table, df in tables.items():
            cols = list(df.columns)
            records = [tuple(row) for row in df.to_numpy()]
            sql = f"INSERT INTO {table} ({','.join(cols)}) VALUES %s ON CONFLICT DO NOTHING"
            execute_values(cur, sql, records)
            logger.info("Loaded %s rows into postgres.%s", len(df), table)
        conn.commit()
    finally:
        cur.close()
        conn.close()


def fetch_and_stage(
    extraction_date: str | None = None,
    source: str | None = None,
    load_postgres: bool = False,
) -> dict[str, Any]:
    extraction_date = extraction_date or datetime.utcnow().strftime("%Y-%m-%d")
    tables = fetch_tables(source)
    info = write_landing(tables, extraction_date)
    if load_postgres:
        if postgres_is_available():
            load_tables_to_postgres(tables)
            info["postgres_loaded"] = True
        else:
            logger.warning(
                "Postgres not reachable at %s:%s — skipped DB load. "
                "Landing parquet files are ready. Start Docker: "
                "docker compose -f docker/docker-compose.yml up -d source-db",
                settings.source_db_host,
                settings.source_db_port,
            )
            info["postgres_loaded"] = False
    info["source"] = source or settings.data_source
    return info
