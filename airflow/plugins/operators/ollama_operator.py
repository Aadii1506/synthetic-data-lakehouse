"""Airflow operator for Ollama LLM calls."""

from airflow.models import BaseOperator


class OllamaOperator(BaseOperator):
    """Invoke Ollama with a prompt template."""

    template_fields = ("prompt",)

    def __init__(self, prompt: str, model: str = "llama3", **kwargs) -> None:
        super().__init__(**kwargs)
        self.prompt = prompt
        self.model = model

    def execute(self, context):
        raise NotImplementedError("Wire to ollama.ollama_client")
