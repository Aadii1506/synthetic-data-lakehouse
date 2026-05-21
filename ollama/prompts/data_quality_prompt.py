DATA_QUALITY_PROMPT = """
Analyze the following dataset summary for quality issues.
Return JSON with keys: quality_score (0-100), issues (list), synthetic_data_risks (list),
overall_assessment (string), ready_for_synthetic_generation (boolean).

Data:
{data_summary}
"""
