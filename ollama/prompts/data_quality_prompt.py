"""Prompt template for data quality analysis."""

DATA_QUALITY_PROMPT = """
Analyze the following dataset summary for quality issues.
Return JSON with keys: issues, severity, recommendations.

Data:
{data_summary}
"""
