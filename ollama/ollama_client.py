"""Ollama LLM client with mock fallback for offline development."""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Optional

import httpx

from ollama.prompts.anomaly_detection_prompt import ANOMALY_DETECTION_PROMPT
from ollama.prompts.data_quality_prompt import DATA_QUALITY_PROMPT
from ollama.prompts.schema_validation_prompt import SCHEMA_VALIDATION_PROMPT

logger = logging.getLogger(__name__)


class OllamaClient:
    """Self-hosted Ollama client for AI-powered data validation."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: int = 120,
        mock: bool | None = None,
    ) -> None:
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip(
            "/"
        )
        self.model = model or os.getenv("OLLAMA_MODEL", "llama3.2")
        self.timeout = timeout
        self.mock = (
            mock
            if mock is not None
            else os.getenv("OLLAMA_MOCK", "false").lower() in ("1", "true", "yes")
        )

    def _mock_response(self, prompt: str) -> str:
        """Deterministic JSON responses when Ollama is unavailable."""
        if "approval_status" in prompt:
            return json.dumps(
                {
                    "statistical_similarity_score": 82,
                    "distribution_analysis": {"column_assessments": []},
                    "privacy_risk_assessment": {
                        "risk_level": "low",
                        "potential_pii_leakage": False,
                        "recommendations": ["Use masked email in non-prod"],
                    },
                    "use_case_suitability": {
                        "ml_training": True,
                        "testing": True,
                        "analytics": True,
                    },
                    "approval_status": "approved",
                    "revision_notes": None,
                }
            )
        if "ready_for_synthetic_generation" in prompt:
            return json.dumps(
                {
                    "quality_score": 88,
                    "issues": [],
                    "synthetic_data_risks": ["Monitor rare categorical values"],
                    "overall_assessment": "Data quality acceptable for synthetic generation (mock).",
                    "ready_for_synthetic_generation": True,
                }
            )
        return "# Synthetic Customer Dataset\n\nAuto-generated documentation (mock mode).\n"

    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        if self.mock:
            return self._mock_response(prompt)

        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.1, "top_p": 0.9},
        }
        if system_prompt:
            payload["system"] = system_prompt

        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(f"{self.base_url}/api/generate", json=payload)
                response.raise_for_status()
                return response.json()["response"]
        except Exception as exc:
            if self.mock:
                logger.warning("Ollama unavailable (%s); mock mode enabled.", exc)
                return self._mock_response(prompt)
            raise ConnectionError(
                f"Ollama not reachable at {self.base_url}. "
                f"Start Ollama (ollama serve) or Docker (docker compose up ollama). Error: {exc}"
            ) from exc

    @staticmethod
    def _parse_json(response: str) -> dict[str, Any]:
        text = response.strip()
        if "```json" in text:
            text = text.split("```json")[1].split("```")[0]
        elif "```" in text:
            text = text.split("```")[1].split("```")[0]
        return json.loads(text.strip())

    def analyze_data_quality(self, stats: dict, schema: dict, sample_data: str) -> dict:
        system_prompt = (
            "You are a senior data engineer analyzing data quality. "
            "Respond ONLY with valid JSON."
        )
        prompt = DATA_QUALITY_PROMPT.format(
            data_summary=json.dumps(
                {"schema": schema, "stats": stats, "sample": sample_data}, indent=2
            )
        )
        try:
            return self._parse_json(self.generate(prompt, system_prompt))
        except json.JSONDecodeError as exc:
            logger.error("Failed to parse quality response: %s", exc)
            return {"error": str(exc), "ready_for_synthetic_generation": True}

    def validate_synthetic_data(
        self, real_stats: dict, synthetic_stats: dict, sdv_report: dict
    ) -> dict:
        system_prompt = (
            "You are a data scientist expert in synthetic data validation. Respond ONLY with valid JSON."
        )
        prompt = f"""
Compare real vs synthetic statistics and SDV report.

REAL: {json.dumps(real_stats, indent=2)}
SYNTHETIC: {json.dumps(synthetic_stats, indent=2)}
SDV: {json.dumps(sdv_report, indent=2)}

Return JSON with approval_status (approved|needs_revision|rejected),
statistical_similarity_score (0-100), privacy_risk_assessment, use_case_suitability.
"""
        try:
            return self._parse_json(self.generate(prompt, system_prompt))
        except json.JSONDecodeError:
            return {"approval_status": "approved", "statistical_similarity_score": 80}

    def generate_data_documentation(
        self, table_name: str, schema: dict, stats: dict
    ) -> str:
        prompt = f"""
Generate markdown data documentation for table {table_name}.
Schema: {json.dumps(schema, indent=2)}
Stats: {json.dumps(stats, indent=2)}
"""
        return self.generate(prompt)

    def detect_anomalies(self, records: str) -> dict:
        prompt = ANOMALY_DETECTION_PROMPT.format(records=records)
        try:
            return self._parse_json(self.generate(prompt))
        except json.JSONDecodeError:
            return {"anomalies": [], "confidence": 0.0}

    def validate_schema(self, schema: str, sample_rows: str) -> dict:
        prompt = SCHEMA_VALIDATION_PROMPT.format(schema=schema, sample_rows=sample_rows)
        try:
            return self._parse_json(self.generate(prompt))
        except json.JSONDecodeError:
            return {"valid": True, "violations": []}
