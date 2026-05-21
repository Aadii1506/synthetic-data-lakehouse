#!/usr/bin/env python
"""
Fetch real data from Kaggle or OpenAPI into landing (+ optional Postgres).

Examples:
  python scripts/fetch_real_data.py --source openapi
  python scripts/fetch_real_data.py --source kaggle
  python scripts/fetch_real_data.py --source openapi --load-postgres
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.config import settings  # noqa: E402
from pipeline.data_sources.fetch import fetch_and_stage  # noqa: E402
from pipeline.ingestion import validate_landing  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch real-world data into landing zone")
    parser.add_argument("--source", choices=["kaggle", "openapi", "postgres"], default=None)
    parser.add_argument("--date", default=datetime.utcnow().strftime("%Y-%m-%d"))
    parser.add_argument("--load-postgres", action="store_true", default=settings.load_postgres_after_fetch)
    parser.add_argument("--no-postgres", action="store_true")
    args = parser.parse_args()

    load_pg = args.load_postgres and not args.no_postgres
    info = fetch_and_stage(
        extraction_date=args.date,
        source=args.source,
        load_postgres=load_pg,
    )
    validate_landing(info)
    logger.info("Fetch complete from %s", info.get("source"))
    for table, meta in info["tables"].items():
        logger.info("  %s: %s rows", table, meta["row_count"])


if __name__ == "__main__":
    main()
