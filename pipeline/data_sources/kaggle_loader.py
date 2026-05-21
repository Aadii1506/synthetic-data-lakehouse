"""Download and normalize Kaggle ecommerce datasets."""

from __future__ import annotations

import logging
import os
import subprocess
import zipfile
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

# Default: Online Retail style dataset (InvoiceNo, CustomerID, StockCode, ...)
DEFAULT_DATASET = "carrie1/ecommerce-data"


def _download_kaggle_dataset(dataset: str, dest_dir: Path) -> Path:
    """Download dataset via Kaggle CLI (requires ~/.kaggle/kaggle.json or env vars)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("KAGGLE_USERNAME", os.getenv("KAGGLE_USERNAME", ""))
    env.setdefault("KAGGLE_KEY", os.getenv("KAGGLE_KEY", ""))

    cmd = ["kaggle", "datasets", "download", "-d", dataset, "-p", str(dest_dir), "--unzip"]
    logger.info("Running: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"Kaggle download failed: {result.stderr or result.stdout}\n"
            "Set KAGGLE_USERNAME/KAGGLE_KEY in .env or place kaggle.json in ~/.kaggle/"
        )

    csv_files = list(dest_dir.glob("*.csv"))
    if not csv_files:
        # try nested zip
        for zf in dest_dir.glob("*.zip"):
            with zipfile.ZipFile(zf, "r") as z:
                z.extractall(dest_dir)
        csv_files = list(dest_dir.glob("**/*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV found after downloading {dataset}")
    return max(csv_files, key=lambda p: p.stat().st_size)


def _normalize_online_retail(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Map Online Retail CSV columns to lakehouse schema."""
    colmap = {c.lower().replace(" ", ""): c for c in df.columns}
    def col(*names):
        for n in names:
            if n in colmap:
                return colmap[n]
        return None

    cust_col = col("customerid", "customer_id")
    invoice_col = col("invoiceno", "invoice_no", "order_id")
    stock_col = col("stockcode", "stock_code", "product_id")
    desc_col = col("description", "product_name", "name")
    qty_col = col("quantity", "qty")
    price_col = col("unitprice", "unit_price", "price")
    date_col = col("invoicedate", "invoice_date", "order_date")
    country_col = col("country")

    if not cust_col or not invoice_col:
        raise ValueError(f"Unrecognized CSV columns: {list(df.columns)}")

    df = df.copy()
    df[cust_col] = df[cust_col].astype(str)
    df[invoice_col] = df[invoice_col].astype(str)

    customers = (
        df.groupby(cust_col)
        .agg(
            country=(country_col, "first") if country_col else (cust_col, "size"),
            registration_date=(date_col, "min") if date_col else (cust_col, "count"),
        )
        .reset_index()
    )
    customers = customers.rename(columns={cust_col: "customer_id"})
    customers["customer_id"] = customers["customer_id"].apply(lambda x: f"CUST-{x}")
    customers["first_name"] = "Customer"
    customers["last_name"] = customers["customer_id"].str.replace("CUST-", "", regex=False)
    customers["email"] = customers["customer_id"].str.lower() + "@retail.kaggle.local"
    customers["date_of_birth"] = "1985-06-15"
    customers["city"] = "Unknown"
    if country_col:
        customers["country"] = customers["country"].fillna("Unknown")
    else:
        customers["country"] = "Unknown"
    customers["registration_date"] = pd.to_datetime(
        customers["registration_date"], errors="coerce"
    ).dt.strftime("%Y-%m-%d")
    customers["updated_at"] = pd.Timestamp.utcnow().isoformat()

    products = (
        df.groupby(stock_col)
        .agg(name=(desc_col, "first") if desc_col else (stock_col, "first"))
        .reset_index()
    )
    products = products.rename(columns={stock_col: "product_id", "name": "name"})
    products["product_id"] = products["product_id"].astype(str).apply(lambda x: f"PROD-{x}")
    products["category"] = "Retail"
    products["price"] = (
        df.groupby(stock_col)[price_col].mean().reset_index()[price_col].values
        if price_col
        else 10.0
    )

    if price_col and qty_col:
        df["_line_total"] = pd.to_numeric(df[qty_col], errors="coerce") * pd.to_numeric(
            df[price_col], errors="coerce"
        )
        orders = (
            df.groupby([invoice_col, cust_col])
            .agg(
                order_total=("_line_total", "sum"),
                order_date=(date_col, "min") if date_col else (invoice_col, "count"),
            )
            .reset_index()
        )
    else:
        orders = df.groupby([invoice_col, cust_col]).size().reset_index(name="order_total")
    orders = orders.rename(columns={invoice_col: "order_id", cust_col: "customer_id"})
    orders["customer_id"] = orders["customer_id"].apply(lambda x: f"CUST-{x}")
    orders["order_id"] = orders["order_id"].astype(str).apply(lambda x: f"ORD-{x}")
    orders["order_date"] = pd.to_datetime(orders["order_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    orders["product_category"] = "Retail"

    transactions = df[[invoice_col, cust_col, stock_col, date_col, price_col, qty_col]].copy()
    transactions = transactions.rename(
        columns={
            invoice_col: "order_id",
            cust_col: "customer_id",
            stock_col: "product_id",
            date_col: "transaction_date",
            price_col: "unit_price",
            qty_col: "quantity",
        }
    )
    transactions["customer_id"] = transactions["customer_id"].apply(lambda x: f"CUST-{x}")
    transactions["order_id"] = transactions["order_id"].astype(str).apply(lambda x: f"ORD-{x}")
    transactions["transaction_id"] = (
        transactions["order_id"] + "-" + transactions.index.astype(str)
    )
    transactions["amount"] = pd.to_numeric(transactions.get("unit_price", 0), errors="coerce") * pd.to_numeric(
        transactions.get("quantity", 1), errors="coerce"
    )
    transactions["transaction_date"] = pd.to_datetime(
        transactions["transaction_date"], errors="coerce"
    ).astype(str)

    return {
        "customers": customers,
        "products": products,
        "orders": orders,
        "transactions": transactions.drop(columns=[c for c in ["unit_price", "quantity", "product_id"] if c in transactions.columns], errors="ignore"),
    }


def load_from_kaggle(
    dataset: str = DEFAULT_DATASET,
    cache_dir: Path | None = None,
) -> dict[str, pd.DataFrame]:
    cache_dir = cache_dir or Path("data/raw/kaggle")
    csv_path = _download_kaggle_dataset(dataset, cache_dir)
    logger.info("Reading Kaggle CSV: %s", csv_path)
    raw = pd.read_csv(csv_path, encoding="latin-1", low_memory=False)
    raw = raw.dropna(subset=[raw.columns[0]])
    return _normalize_online_retail(raw)
