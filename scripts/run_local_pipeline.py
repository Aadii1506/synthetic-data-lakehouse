#!/usr/bin/env python
"""
End-to-end pipeline with REAL data and REAL Ollama (no mocks).

Prerequisites:
  1. Ollama running: ollama serve  (or Docker ollama service)
  2. ollama pull llama3.2
  3. Fetch data: python scripts/fetch_real_data.py --source openapi

Usage:
  python scripts/run_local_pipeline.py
  python scripts/run_local_pipeline.py --source kaggle
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.config import settings  # noqa: E402
from pipeline.data_sources.fetch import fetch_and_stage  # noqa: E402
from pipeline.etl_local import build_gold, load_bronze, load_silver  # noqa: E402
from pipeline.ingestion import validate_landing  # noqa: E402
from pipeline.quality_runner import validate_silver_layer  # noqa: E402
from ollama.ollama_client import OllamaClient  # noqa: E402
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def ensure_ollama_ready() -> None:
    import httpx

    url = settings.ollama_base_url.rstrip("/")
    if settings.ollama_mock:
        logger.warning("OLLAMA_MOCK is enabled — set OLLAMA_MOCK=false for real LLM.")
        return
    try:
        r = httpx.get(f"{url}/api/tags", timeout=10)
        r.raise_for_status()
        logger.info("Ollama ready at %s", url)
    except Exception as exc:
        raise SystemExit(
            f"Ollama not reachable at {url}. Start with: ollama serve\n"
            f"Or Docker: docker compose -f docker/docker-compose.yml up -d ollama\n"
            f"Error: {exc}"
        ) from exc


def main() -> None:
    parser = argparse.ArgumentParser(description="Run lakehouse pipeline (real data + Ollama)")
    parser.add_argument("--date", default=datetime.utcnow().strftime("%Y-%m-%d"))
    parser.add_argument("--source", choices=["kaggle", "openapi", "postgres"], default=None)
    parser.add_argument("--skip-fetch", action="store_true")
    parser.add_argument("--skip-sdv", action="store_true")
    parser.add_argument("--sdv-epochs", type=int, default=None)
    args = parser.parse_args()

    os.environ.setdefault("OLLAMA_MOCK", "false")
    if args.sdv_epochs:
        os.environ["SDV_EPOCHS"] = str(args.sdv_epochs)

    # Reload settings after env changes
    from importlib import reload
    import pipeline.config as cfg

    reload(cfg)
    from pipeline.config import settings as cfg_settings

    global settings
    settings = cfg_settings

    settings.ensure_dirs()
    run_date = args.date
    logger.info("=== Pipeline %s | source=%s | ollama=%s ===", run_date, settings.data_source, settings.ollama_base_url)

    ensure_ollama_ready()

    if not args.skip_fetch:
        info = fetch_and_stage(run_date, source=args.source, load_postgres=False)
        validate_landing(info)
    else:
        info = {
            "extraction_date": run_date,
            "tables": {
                t: {"path": str(settings.landing_dir / t / run_date / f"{t}.parquet")}
                for t in settings.tables
            },
        }
        validate_landing(info)

    load_bronze(run_date)
    load_silver(run_date)
    validate_silver_layer(run_date)
    gold_df = build_gold(run_date)
    logger.info("Gold rows: %s", len(gold_df))

    client = OllamaClient(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        mock=False,
    )
    from pipeline.synthetic_gen import compute_column_stats, evaluate_synthetic, train_and_generate

    stats = compute_column_stats(gold_df)
    schema = {c: str(gold_df[c].dtype) for c in gold_df.columns}
    assessment = client.analyze_data_quality(stats, schema, gold_df.head(10).to_string())
    logger.info("Ollama assessment: %s", assessment)

    if not assessment.get("ready_for_synthetic_generation", True):
        logger.error("Ollama blocked synthetic generation.")
        sys.exit(1)

    if args.skip_sdv:
        logger.info("Skipping SDV.")
        return

    result = train_and_generate(gold_df, run_date)
    import pandas as pd

    synthetic_df = pd.read_parquet(result["synthetic_path"])
    report = evaluate_synthetic(gold_df, synthetic_df, run_date)
    ai = client.validate_synthetic_data(
        result["real_stats"],
        result["synthetic_stats"],
        {"quality_score": report["sdv_quality_score"]},
    )
    logger.info(
        "Done | SDV=%.3f | stats=%s | Ollama=%s | mode=%s",
        report["sdv_quality_score"],
        report["statistical_summary"].get("overall_assessment"),
        ai.get("approval_status"),
        result.get("mode"),
    )
    logger.info("Dashboard: streamlit run dashboard/app.py  →  http://localhost:8501")


if __name__ == "__main__":
    main()
