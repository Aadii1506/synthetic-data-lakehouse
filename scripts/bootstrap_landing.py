#!/usr/bin/env python
"""Create landing parquet files from seed.sql data (offline, no Postgres)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.config import settings  # noqa: E402


def bootstrap() -> None:
    settings.ensure_dirs()
    out = settings.data_dir / "seed_landing"
    out.mkdir(parents=True, exist_ok=True)

    customers = pd.DataFrame(
        [
            ("CUST-000001", "Alice", "Johnson", "alice.j@email.com", "1992-03-15", "USA", "New York", "2020-01-10", "2024-06-01"),
            ("CUST-000002", "Bob", "Smith", "bob.smith@email.com", "1985-07-22", "UK", "London", "2019-05-20", "2024-06-02"),
            ("CUST-000003", "Carol", "Davis", "carol.d@email.com", "1998-11-08", "USA", "Chicago", "2021-08-14", "2024-06-03"),
            ("CUST-000004", "David", "Wilson", "david.w@email.com", "1978-01-30", "Canada", "Toronto", "2018-03-25", "2024-06-04"),
            ("CUST-000005", "Eva", "Brown", "eva.brown@email.com", "1995-09-12", "Germany", "Berlin", "2022-02-18", "2024-06-05"),
            ("CUST-000006", "Frank", "Miller", "frank.m@email.com", "1988-04-05", "USA", "Boston", "2020-11-30", "2024-06-06"),
            ("CUST-000007", "Grace", "Lee", "grace.lee@email.com", "1990-12-20", "Australia", "Sydney", "2019-09-09", "2024-06-07"),
            ("CUST-000008", "Henry", "Clark", "henry.c@email.com", "1982-06-17", "UK", "Manchester", "2017-07-15", "2024-06-08"),
            ("CUST-000009", "Ivy", "Hall", "ivy.hall@email.com", "1999-02-28", "USA", "Seattle", "2023-01-22", "2024-06-09"),
            ("CUST-000010", "Jack", "Young", "jack.y@email.com", "1975-10-03", "France", "Paris", "2016-04-11", "2024-06-10"),
        ],
        columns=[
            "customer_id", "first_name", "last_name", "email", "date_of_birth",
            "country", "city", "registration_date", "updated_at",
        ],
    )
    products = pd.DataFrame(
        [
            ("PROD-001", "Wireless Headphones", "Electronics", 149.99),
            ("PROD-002", "Running Shoes", "Apparel", 89.50),
            ("PROD-003", "Coffee Maker", "Home", 79.00),
            ("PROD-004", "Laptop Stand", "Electronics", 45.00),
            ("PROD-005", "Yoga Mat", "Sports", 29.99),
        ],
        columns=["product_id", "name", "category", "price"],
    )
    orders = pd.DataFrame(
        [
            ("ORD-10001", "CUST-000001", "2024-01-15", 149.99, "Electronics"),
            ("ORD-10002", "CUST-000001", "2024-03-20", 89.50, "Apparel"),
            ("ORD-10003", "CUST-000002", "2024-02-10", 79.00, "Home"),
            ("ORD-10004", "CUST-000003", "2024-04-05", 174.99, "Electronics"),
            ("ORD-10005", "CUST-000004", "2024-01-28", 45.00, "Electronics"),
            ("ORD-10006", "CUST-000005", "2024-05-12", 119.49, "Sports"),
            ("ORD-10007", "CUST-000006", "2024-03-08", 149.99, "Electronics"),
            ("ORD-10008", "CUST-000007", "2024-02-22", 89.50, "Apparel"),
            ("ORD-10009", "CUST-000008", "2024-04-18", 79.00, "Home"),
            ("ORD-10010", "CUST-000009", "2024-05-30", 45.00, "Electronics"),
            ("ORD-10011", "CUST-000010", "2024-01-05", 239.48, "Electronics"),
            ("ORD-10012", "CUST-000002", "2024-05-01", 29.99, "Sports"),
        ],
        columns=["order_id", "customer_id", "order_date", "order_total", "product_category"],
    )
    transactions = pd.DataFrame(
        [
            ("TXN-50001", "CUST-000001", "ORD-10001", "2024-01-15 10:30:00", 149.99),
            ("TXN-50002", "CUST-000001", "ORD-10002", "2024-03-20 14:15:00", 89.50),
            ("TXN-50003", "CUST-000002", "ORD-10003", "2024-02-10 09:00:00", 79.00),
            ("TXN-50004", "CUST-000003", "ORD-10004", "2024-04-05 18:45:00", 174.99),
            ("TXN-50005", "CUST-000004", "ORD-10005", "2024-01-28 11:20:00", 45.00),
            ("TXN-50006", "CUST-000005", "ORD-10006", "2024-05-12 16:30:00", 119.49),
            ("TXN-50007", "CUST-000006", "ORD-10007", "2024-03-08 08:55:00", 149.99),
            ("TXN-50008", "CUST-000007", "ORD-10008", "2024-02-22 13:10:00", 89.50),
            ("TXN-50009", "CUST-000008", "ORD-10009", "2024-04-18 20:00:00", 79.00),
            ("TXN-50010", "CUST-000009", "ORD-10010", "2024-05-30 12:40:00", 45.00),
            ("TXN-50011", "CUST-000010", "ORD-10011", "2024-01-05 07:25:00", 239.48),
            ("TXN-50012", "CUST-000002", "ORD-10012", "2024-05-01 15:05:00", 29.99),
            ("TXN-50013", "CUST-000003", "ORD-10004", "2024-04-06 10:00:00", 50.00),
            ("TXN-50014", "CUST-000001", "ORD-10001", "2024-01-16 09:30:00", 25.00),
        ],
        columns=["transaction_id", "customer_id", "order_id", "transaction_date", "amount"],
    )

    for name, df in [
        ("customers", customers),
        ("products", products),
        ("orders", orders),
        ("transactions", transactions),
    ]:
        path = out / f"{name}.parquet"
        df.to_parquet(path, index=False)
        print(f"Wrote {path} ({len(df)} rows)")


if __name__ == "__main__":
    bootstrap()
