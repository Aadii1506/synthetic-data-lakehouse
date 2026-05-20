"""Prompt template for anomaly detection."""

ANOMALY_DETECTION_PROMPT = """
Identify anomalies in the following records.
Return JSON with keys: anomalies, confidence, explanation.

Records:
{records}
"""
