"""Central configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


def _path(env_key: str, default: Path) -> Path:
    raw = os.getenv(env_key)
    return Path(raw) if raw else default


@dataclass
class Settings:
    project_root: Path = PROJECT_ROOT
    data_dir: Path = _path("DATA_DIR", PROJECT_ROOT / "data")
    landing_dir: Path = _path("LANDING_DIR", PROJECT_ROOT / "data" / "landing")
    bronze_dir: Path = _path("BRONZE_DIR", PROJECT_ROOT / "data" / "bronze")
    silver_dir: Path = _path("SILVER_DIR", PROJECT_ROOT / "data" / "silver")
    gold_dir: Path = _path("GOLD_DIR", PROJECT_ROOT / "data" / "gold")
    synthetic_dir: Path = _path("SYNTHETIC_DIR", PROJECT_ROOT / "data" / "synthetic")
    reports_dir: Path = _path("REPORTS_DIR", PROJECT_ROOT / "data" / "reports")
    models_dir: Path = _path("MODELS_DIR", PROJECT_ROOT / "data" / "models")

    # Source database
    source_db_host: str = os.getenv("SOURCE_DB_HOST", "localhost")
    source_db_port: int = int(os.getenv("SOURCE_DB_PORT", "5433"))
    source_db_name: str = os.getenv("SOURCE_DB_NAME", "ecommerce_db")
    source_db_user: str = os.getenv("SOURCE_DB_USER", "source_user")
    source_db_password: str = os.getenv("SOURCE_DB_PASSWORD", "source_pass")

    # Ollama
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.2")
    ollama_mock: bool = os.getenv("OLLAMA_MOCK", "false").lower() in ("1", "true", "yes")

    # SDV / validation thresholds
    sdv_epochs: int = int(os.getenv("SDV_EPOCHS", "50"))
    sdv_quality_threshold: float = float(os.getenv("SDV_QUALITY_THRESHOLD", "0.75"))
    synthetic_multiplier: int = int(os.getenv("SYNTHETIC_MULTIPLIER", "2"))

    # Real data sources: kaggle | openapi | postgres
    data_source: str = os.getenv("DATA_SOURCE", "openapi")
    kaggle_dataset: str = os.getenv("KAGGLE_DATASET", "carrie1/ecommerce-data")
    openapi_user_limit: int = int(os.getenv("OPENAPI_USER_LIMIT", "30"))
    openapi_cart_limit: int = int(os.getenv("OPENAPI_CART_LIMIT", "20"))
    load_postgres_after_fetch: bool = os.getenv("LOAD_POSTGRES_AFTER_FETCH", "false").lower() in (
        "1",
        "true",
        "yes",
    )

    # Databricks (optional)
    databricks_bronze_job_id: str = os.getenv("DATABRICKS_BRONZE_JOB_ID", "")
    databricks_silver_job_id: str = os.getenv("DATABRICKS_SILVER_JOB_ID", "")
    databricks_gold_job_id: str = os.getenv("DATABRICKS_GOLD_JOB_ID", "")

    tables: tuple[str, ...] = ("customers", "orders", "products", "transactions")

    @property
    def gold_customer_360_path(self) -> Path:
        return self.gold_dir / "customer_360" / "latest.parquet"

    @property
    def source_db_dsn(self) -> dict[str, str | int]:
        return {
            "host": self.source_db_host,
            "port": self.source_db_port,
            "database": self.source_db_name,
            "user": self.source_db_user,
            "password": self.source_db_password,
        }

    def ensure_dirs(self) -> None:
        for path in (
            self.landing_dir,
            self.bronze_dir,
            self.silver_dir,
            self.gold_dir,
            self.synthetic_dir,
            self.reports_dir,
            self.models_dir,
            self.gold_dir / "customer_360",
        ):
            path.mkdir(parents=True, exist_ok=True)


settings = Settings()
