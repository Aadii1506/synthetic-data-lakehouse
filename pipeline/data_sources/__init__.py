"""Real-world data ingestion (Kaggle, OpenAPI, Postgres)."""

from pipeline.data_sources.fetch import fetch_and_stage, load_tables_to_postgres

__all__ = ["fetch_and_stage", "load_tables_to_postgres"]
