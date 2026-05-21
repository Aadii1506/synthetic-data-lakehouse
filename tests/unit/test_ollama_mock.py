"""Tests for Ollama client mock mode."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from ollama.ollama_client import OllamaClient


def test_mock_quality_assessment():
    client = OllamaClient(mock=True)
    result = client.analyze_data_quality({}, {"a": "int"}, "sample")
    assert result.get("ready_for_synthetic_generation") is True
    assert "quality_score" in result


def test_mock_synthetic_validation():
    client = OllamaClient(mock=True)
    result = client.validate_synthetic_data({}, {}, {"quality_score": 0.9})
    assert result.get("approval_status") == "approved"
