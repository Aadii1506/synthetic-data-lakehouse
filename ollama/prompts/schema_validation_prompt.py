"""Prompt template for schema validation."""

SCHEMA_VALIDATION_PROMPT = """
Validate that the sample rows conform to the schema.
Return JSON with keys: valid, violations, suggestions.

Schema:
{schema}

Sample rows:
{sample_rows}
"""
