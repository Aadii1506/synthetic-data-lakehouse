"""Ollama HTTP client."""

import os
from typing import Any

import requests


class OllamaClient:
    def __init__(
        self,
        base_url: str | None = None,
        model: str = "llama3",
    ) -> None:
        self.base_url = (base_url or os.getenv("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.model = model

    def generate(self, prompt: str, **options: Any) -> str:
        response = requests.post(
            f"{self.base_url}/api/generate",
            json={"model": self.model, "prompt": prompt, "stream": False, **options},
            timeout=120,
        )
        response.raise_for_status()
        return response.json().get("response", "")
