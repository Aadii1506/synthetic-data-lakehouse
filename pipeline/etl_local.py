"""Local pandas-based bronze / silver / gold ETL (mirrors Databricks notebooks)."""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime

import numpy as np
import pandas as pd

from pipeline.config import settings

logger = logging.getLogger(__name__)


def _record_hash(row: pd.Series) -> str:
    payload = "|".join(str(v) for v in row.values)
    return hashlib.md5(payload.encode()).hexdigest()


def load_bronze(extraction_date: str) -> dict[str, int]:
    """Ingest landing parquet into bronze layer."""
    settings.ensure_dirs()
    counts: dict[str, int] = {}

    for table in settings.tables:
        source = settings.landing_dir / table / extraction_date / f"{table}.parquet"
        if not source.exists():
            raise FileNotFoundError(f"Missing landing file: {source}")

        df = pd.read_parquet(source)
        df["_ingestion_timestamp"] = datetime.utcnow()
        df["_ingestion_date"] = extraction_date
        df["_source_system"] = "ecommerce_postgresql"
        df["_source_table"] = table
        df["_pipeline_version"] = "1.0.0"
        df["_record_hash"] = df.apply(_record_hash, axis=1)

        target = settings.bronze_dir / table / f"{extraction_date}.parquet"
        target.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(target, index=False)
        counts[table] = len(df)
        logger.info("Bronze %s: %s rows", table, len(df))

    return counts


def _transform_customers(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("updated_at", ascending=False).drop_duplicates("customer_id")
    df["first_name"] = df["first_name"].str.strip().str.title()
    df["last_name"] = df["last_name"].str.strip().str.title()
    df["full_name"] = df["first_name"] + " " + df["last_name"]
    df["email"] = df["email"].str.strip().str.lower()
    df["email_valid"] = df["email"].str.match(
        r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$", na=False
    )
    df["email_masked"] = df["email"].str.replace(
        r"(^[^@]{3})[^@]*(@.*$)", r"\1***\2", regex=True
    )
    dob = pd.to_datetime(df["date_of_birth"], errors="coerce").dt.tz_localize(None)
    today = pd.Timestamp.now().normalize()
    df["age"] = pd.to_numeric((today - dob).dt.days / 365.25, errors="coerce").astype("float")
    df["age_group"] = pd.cut(
        df["age"],
        bins=[0, 25, 40, 55, 200],
        labels=["Gen-Z", "Millennial", "Gen-X", "Boomer+"],
        right=False,
    ).astype(str)
    df["dq_passed"] = df["email_valid"] & df["first_name"].notna()
    df["_silver_timestamp"] = datetime.utcnow()
    df["_processing_date"] = df["_ingestion_date"]
    return df


def _transform_transactions(df: pd.DataFrame) -> pd.DataFrame:
    df["transaction_date"] = pd.to_datetime(df["transaction_date"], errors="coerce")
    df["transaction_hour"] = df["transaction_date"].dt.hour
    df["is_weekend"] = df["transaction_date"].dt.dayofweek >= 5
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0)
    df["_silver_timestamp"] = datetime.utcnow()
    df["_processing_date"] = df["_ingestion_date"]
    return df


def _transform_orders(df: pd.DataFrame) -> pd.DataFrame:
    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
    df["order_total"] = pd.to_numeric(df["order_total"], errors="coerce").fillna(0)
    df["_silver_timestamp"] = datetime.utcnow()
    df["_processing_date"] = df["_ingestion_date"]
    return df


def load_silver(extraction_date: str) -> dict[str, int]:
    """Transform bronze to silver."""
    settings.ensure_dirs()
    counts: dict[str, int] = {}

    transforms = {
        "customers": _transform_customers,
        "transactions": _transform_transactions,
        "orders": _transform_orders,
        "products": lambda d: d.assign(
            _silver_timestamp=datetime.utcnow(),
            _processing_date=d["_ingestion_date"],
        ),
    }

    for table, transform in transforms.items():
        bronze_path = settings.bronze_dir / table / f"{extraction_date}.parquet"
        df = pd.read_parquet(bronze_path)
        silver_df = transform(df)
        target = settings.silver_dir / table / f"{extraction_date}.parquet"
        target.parent.mkdir(parents=True, exist_ok=True)
        silver_df.to_parquet(target, index=False)
        counts[table] = len(silver_df)

    return counts


def build_gold(extraction_date: str) -> pd.DataFrame:
    """Build customer_360 gold dataset for synthetic generation."""
    settings.ensure_dirs()

    customers = pd.read_parquet(settings.silver_dir / "customers" / f"{extraction_date}.parquet")
    orders = pd.read_parquet(settings.silver_dir / "orders" / f"{extraction_date}.parquet")
    transactions = pd.read_parquet(
        settings.silver_dir / "transactions" / f"{extraction_date}.parquet"
    )

    customers = customers[customers["dq_passed"] == True]  # noqa: E712

    order_metrics = (
        orders.groupby("customer_id")
        .agg(
            total_orders=("order_id", "nunique"),
            lifetime_value=("order_total", "sum"),
            avg_order_value=("order_total", "mean"),
            first_order_date=("order_date", "min"),
            last_order_date=("order_date", "max"),
            categories_purchased=("product_category", "nunique"),
        )
        .reset_index()
    )
    order_metrics["customer_tenure_days"] = (
        order_metrics["last_order_date"] - order_metrics["first_order_date"]
    ).dt.days

    txn_metrics = (
        transactions.groupby("customer_id")
        .agg(
            total_transactions=("transaction_id", "count"),
            avg_transaction_amount=("amount", "mean"),
            std_transaction_amount=("amount", "std"),
            max_transaction_amount=("amount", "max"),
            weekend_transactions=("is_weekend", "sum"),
        )
        .reset_index()
    )

    base = customers[
        [
            "customer_id",
            "full_name",
            "email_masked",
            "age",
            "age_group",
            "country",
            "city",
            "registration_date",
            "dq_passed",
        ]
    ].rename(columns={"email_masked": "email"})

    gold = base.merge(order_metrics, on="customer_id", how="left").merge(
        txn_metrics, on="customer_id", how="left"
    )

    last_order = pd.to_datetime(gold["last_order_date"], errors="coerce").dt.tz_localize(None)
    gold["recency_days"] = (pd.Timestamp.now().normalize() - last_order).dt.days
    def _ntile_score(series: pd.Series, n: int = 5) -> pd.Series:
        ranks = series.fillna(0).rank(method="first")
        q = min(n, max(int(ranks.nunique()), 1))
        return pd.qcut(ranks, q, labels=False, duplicates="drop") + 1

    gold["r_score"] = _ntile_score(gold["recency_days"])
    gold["f_score"] = _ntile_score(gold["total_orders"].fillna(0))
    gold["m_score"] = _ntile_score(gold["lifetime_value"].fillna(0))
    gold["rfm_total_score"] = gold["r_score"] + gold["f_score"] + gold["m_score"]

    def segment(row: pd.Series) -> str:
        total = row["rfm_total_score"]
        if total >= 13:
            return "Champions"
        if row["r_score"] >= 4 and row["f_score"] >= 4:
            return "Loyal Customers"
        if row["r_score"] >= 4 and row["f_score"] <= 2:
            return "New Customers"
        if row["r_score"] <= 2 and row["f_score"] >= 4:
            return "At Risk"
        if row["r_score"] <= 2:
            return "Churned"
        return "Regular"

    gold["customer_segment"] = gold.apply(segment, axis=1)
    gold["_gold_timestamp"] = datetime.utcnow()
    gold = gold.replace({np.nan: None})

    latest = settings.gold_customer_360_path
    latest.parent.mkdir(parents=True, exist_ok=True)
    gold.to_parquet(latest, index=False)
    dated = settings.gold_dir / "customer_360" / f"{extraction_date}.parquet"
    gold.to_parquet(dated, index=False)
    logger.info("Gold customer_360: %s customers -> %s", len(gold), latest)
    return gold
