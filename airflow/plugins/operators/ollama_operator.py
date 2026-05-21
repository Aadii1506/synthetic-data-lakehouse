# airflow/plugins/operators/ollama_operator.py

from airflow.models import BaseOperator
from airflow.utils.decorators import apply_defaults
import httpx
import json
import logging
from typing import Optional, Callable

logger = logging.getLogger(__name__)


class OllamaAnalysisOperator(BaseOperator):
    """
    Custom Airflow Operator for Ollama LLM analysis tasks
    
    Example:
        analyze = OllamaAnalysisOperator(
            task_id='analyze_data_quality',
            ollama_url='http://ollama:11434',
            model='llama3.2',
            prompt_callable=build_prompt,
            output_key='analysis_result'
        )
    """
    
    template_fields = ["prompt", "model"]
    ui_color = "#7B68EE"
    ui_fgcolor = "#FFFFFF"
    
    @apply_defaults
    def __init__(
        self,
        ollama_url: str,
        model: str = "llama3.2",
        prompt: Optional[str] = None,
        prompt_callable: Optional[Callable] = None,
        system_prompt: Optional[str] = None,
        output_key: str = "ollama_result",
        expect_json: bool = True,
        timeout: int = 180,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.ollama_url = ollama_url
        self.model = model
        self.prompt = prompt
        self.prompt_callable = prompt_callable
        self.system_prompt = system_prompt
        self.output_key = output_key
        self.expect_json = expect_json
        self.timeout = timeout
    
    def execute(self, context):
        """Execute Ollama analysis"""
        # Build prompt
        if self.prompt_callable:
            final_prompt = self.prompt_callable(context)
        elif self.prompt:
            final_prompt = self.prompt
        else:
            raise ValueError("Either prompt or prompt_callable must be provided")
        
        logger.info(f"Sending request to Ollama model: {self.model}")
        
        payload = {
            "model": self.model,
            "prompt": final_prompt,
            "stream": False,
            "options": {"temperature": 0.1}
        }
        
        if self.system_prompt:
            payload["system"] = self.system_prompt
        
        # Call Ollama
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(
                f"{self.ollama_url}/api/generate",
                json=payload
            )
            response.raise_for_status()
        
        raw_response = response.json()["response"]
        logger.info(f"Received response ({len(raw_response)} chars)")
        
        # Parse JSON if expected
        if self.expect_json:
            try:
                if "```json" in raw_response:
                    raw_response = raw_response.split("```json")[1].split("```")[0]
                result = json.loads(raw_response.strip())
            except json.JSONDecodeError as e:
                logger.warning(f"JSON parse failed: {e}")
                result = {"raw_response": raw_response, "parse_error": str(e)}
        else:
            result = raw_response
        
        # Push to XCom
        context['ti'].xcom_push(key=self.output_key, value=result)
        logger.info(f"Result pushed to XCom key: {self.output_key}")
        
        return result