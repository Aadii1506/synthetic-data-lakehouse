"""
Lakehouse dashboard — open http://localhost:8501

  streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.config import settings  # noqa: E402

st.set_page_config(page_title="Synthetic Data Lakehouse", layout="wide")
st.title("Synthetic Data Lakehouse")
st.caption("Real data → Bronze → Silver → Gold → SDV synthetic + Ollama validation")

# Sidebar — service health
st.sidebar.header("Services")
ports = {
    "Airflow UI": "http://localhost:8080",
    "Ollama API": settings.ollama_base_url,
    "Dashboard": "http://localhost:8501",
    "Source DB": f"localhost:{settings.source_db_port}",
}
for name, url in ports.items():
    st.sidebar.markdown(f"**{name}:** [{url}]({url})")

ollama_ok = False
try:
    r = requests.get(f"{settings.ollama_base_url}/api/tags", timeout=3)
    ollama_ok = r.status_code == 200
    models = [m.get("name") for m in r.json().get("models", [])]
    st.sidebar.success(f"Ollama online — models: {', '.join(models[:3]) or 'none'}")
except Exception as exc:
    st.sidebar.error(f"Ollama offline: {exc}")

tab1, tab2, tab3, tab4 = st.tabs(["Gold (real)", "Synthetic", "Validation", "Landing/raw"])

gold_path = settings.gold_customer_360_path
with tab1:
    if gold_path.exists():
        gold = pd.read_parquet(gold_path)
        st.metric("Customers", len(gold))
        cols = [c for c in ["customer_id", "full_name", "email", "country", "customer_segment", "lifetime_value", "total_orders"] if c in gold.columns]
        st.dataframe(gold[cols], use_container_width=True)
        if "customer_segment" in gold.columns:
            st.bar_chart(gold["customer_segment"].value_counts())
    else:
        st.warning("No gold data yet. Run: `python scripts/run_local_pipeline.py`")

with tab2:
    syn_dirs = sorted((settings.synthetic_dir / "customers").glob("*/data.parquet"))
    if syn_dirs:
        syn = pd.read_parquet(syn_dirs[-1])
        st.metric("Synthetic rows", len(syn))
        st.dataframe(syn.head(100), use_container_width=True)
    else:
        st.warning("No synthetic data yet.")

with tab3:
    reports = sorted(settings.reports_dir.glob("validation_*.json"))
    if reports:
        with open(reports[-1], encoding="utf-8") as fh:
            report = json.load(fh)
        c1, c2, c3 = st.columns(3)
        c1.metric("SDV score", f"{report.get('sdv_quality_score', 0):.2f}")
        stat = report.get("statistical_summary", {})
        c2.metric("Statistical pass rate", f"{stat.get('pass_rate', 0)}%")
        c3.metric("Passed", str(report.get("passed")))
        st.json(report)
    else:
        st.info("No validation reports yet.")

with tab4:
    landing_dates = sorted({p.parent.name for p in settings.landing_dir.glob("*/*/*.parquet")})
    if landing_dates:
        date = st.selectbox("Extraction date", landing_dates, index=len(landing_dates) - 1)
        table = st.selectbox("Table", list(settings.tables))
        p = settings.landing_dir / table / date / f"{table}.parquet"
        if p.exists():
            st.dataframe(pd.read_parquet(p).head(200), use_container_width=True)
    else:
        st.warning("No landing data. Run: `python scripts/fetch_real_data.py`")

st.sidebar.markdown("---")
st.sidebar.markdown(f"**DATA_SOURCE:** `{settings.data_source}`")
st.sidebar.markdown(f"**OLLAMA_MOCK:** `{settings.ollama_mock}`")
