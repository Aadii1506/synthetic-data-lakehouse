"""Fetch real ecommerce-shaped data from public HTTP APIs."""

from __future__ import annotations

import logging
from datetime import datetime

import httpx
import pandas as pd

logger = logging.getLogger(__name__)

FAKESTORE_PRODUCTS = "https://fakestoreapi.com/products"
DUMMYJSON_USERS = "https://dummyjson.com/users"
DUMMYJSON_CARTS = "https://dummyjson.com/carts"


def _get_json(url: str, params: dict | None = None, timeout: float = 120.0) -> dict | list:
    with httpx.Client(timeout=timeout) as client:
        for attempt in range(3):
            try:
                response = client.get(url, params=params or {})
                response.raise_for_status()
                return response.json()
            except httpx.TimeoutException:
                if attempt == 2:
                    raise
                logger.warning("Retry %s for %s", attempt + 1, url)


def load_from_openapi(user_limit: int = 100, cart_limit: int = 50) -> dict[str, pd.DataFrame]:
    """
    Build customers, products, orders, transactions from Fake Store + DummyJSON.
    These are live public APIs (no API key required).
    """
    logger.info("Fetching products from Fake Store API...")
    products_raw = _get_json(FAKESTORE_PRODUCTS)
    products = pd.DataFrame(
        [
            {
                "product_id": f"PROD-{p['id']:05d}",
                "name": p["title"],
                "category": p.get("category", "general"),
                "price": float(p.get("price", 0)),
            }
            for p in products_raw
        ]
    )

    logger.info("Fetching users from DummyJSON...")
    users_payload = _get_json(DUMMYJSON_USERS, {"limit": user_limit})
    users = users_payload.get("users", users_payload) if isinstance(users_payload, dict) else users_payload
    customers = pd.DataFrame(
        [
            {
                "customer_id": f"CUST-{u['id']:06d}",
                "first_name": u.get("firstName", ""),
                "last_name": u.get("lastName", ""),
                "email": u.get("email", ""),
                "date_of_birth": (u.get("birthDate") or "1990-01-01")[:10],
                "country": (u.get("address") or {}).get("country", "Unknown"),
                "city": (u.get("address") or {}).get("city", "Unknown"),
                "registration_date": "2020-01-01",
                "updated_at": datetime.utcnow().isoformat(),
            }
            for u in users
        ]
    )

    logger.info("Fetching carts from DummyJSON...")
    carts_payload = _get_json(DUMMYJSON_CARTS, {"limit": cart_limit})
    carts = carts_payload.get("carts", carts_payload)

    order_rows = []
    txn_rows = []
    for cart in carts:
        order_id = f"ORD-{cart['id']:06d}"
        user_id = cart.get("userId", 0)
        customer_id = f"CUST-{user_id:06d}"
        total = float(cart.get("total", 0))
        discounted = float(cart.get("discountedTotal", total))
        category = "Mixed"
        products_in_cart = cart.get("products") or []
        if products_in_cart:
            category = products_in_cart[0].get("category", "Mixed") or "Mixed"

        order_rows.append(
            {
                "order_id": order_id,
                "customer_id": customer_id,
                "order_date": datetime.utcnow().strftime("%Y-%m-%d"),
                "order_total": discounted,
                "product_category": category,
            }
        )
        for idx, item in enumerate(products_in_cart):
            txn_rows.append(
                {
                    "transaction_id": f"TXN-{cart['id']:06d}-{idx:03d}",
                    "customer_id": customer_id,
                    "order_id": order_id,
                    "transaction_date": datetime.utcnow().isoformat(),
                    "amount": float(item.get("total", item.get("price", 0))),
                }
            )

    orders = pd.DataFrame(order_rows)
    transactions = pd.DataFrame(txn_rows)

    # Keep only customers referenced in orders
    valid_ids = set(orders["customer_id"].unique())
    customers = customers[customers["customer_id"].isin(valid_ids)].copy()

    logger.info(
        "OpenAPI load: %s customers, %s products, %s orders, %s transactions",
        len(customers),
        len(products),
        len(orders),
        len(transactions),
    )
    return {
        "customers": customers,
        "products": products,
        "orders": orders,
        "transactions": transactions,
    }
