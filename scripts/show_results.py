#!/usr/bin/env python
"""Pretty-print pipeline outputs after a run."""

import json
from pathlib import Path

import pandas as pd

pd.set_option("display.max_columns", 12)
pd.set_option("display.width", 200)

root = Path(__file__).resolve().parents[1] / "data"
cols = [
    "customer_id",
    "full_name",
    "email",
    "country",
    "age_group",
    "customer_segment",
    "lifetime_value",
    "total_orders",
]

print("=" * 70)
print("  SYNTHETIC DATA LAKEHOUSE — PIPELINE RUN SUMMARY")
print("=" * 70)

print("\nData layout:")
for p in sorted(root.rglob("*")):
    if p.is_file() and p.suffix in (".parquet", ".json"):
        print(f"  {p.relative_to(root)}  ({p.stat().st_size:,} bytes)")

gold = pd.read_parquet(root / "gold/customer_360/latest.parquet")
print("\n" + "=" * 70)
print("  GOLD — customer_360 (real data)")
print("=" * 70)
print(gold[[c for c in cols if c in gold.columns]].to_string(index=False))
print(f"\n  Rows: {len(gold)}  |  Columns: {len(gold.columns)}")

syn_paths = list((root / "synthetic/customers").glob("*/data.parquet"))
if syn_paths:
    syn = pd.read_parquet(syn_paths[-1])
    print("\n" + "=" * 70)
    print("  SYNTHETIC — generated customers")
    print("=" * 70)
    print(syn[[c for c in cols if c in syn.columns]].head(10).to_string(index=False))
    print(f"\n  Rows: {len(syn)}")

reports = sorted((root / "reports").glob("validation_*.json"))
if reports:
    with open(reports[-1], encoding="utf-8") as fh:
        report = json.load(fh)
    print("\n" + "=" * 70)
    print("  VALIDATION REPORT")
    print("=" * 70)
    stat = report.get("statistical_summary", {})
    print(f"  SDV quality score:   {report.get('sdv_quality_score', 0):.2f}")
    print(f"  Statistical pass:    {stat.get('pass_rate', 0)}% ({stat.get('passed')}/{stat.get('total_tests')} tests)")
    print(f"  Assessment:          {stat.get('overall_assessment', '?')}")
    print(f"  Pipeline passed:     {report.get('passed')}")

print("\n" + "=" * 70)
print("  CUSTOMER SEGMENTS")
print("=" * 70)
print("  Gold:")
print(gold["customer_segment"].value_counts().to_string())
if syn_paths:
    print("  Synthetic:")
    print(syn["customer_segment"].value_counts().to_string())

print("\n" + "=" * 70)
