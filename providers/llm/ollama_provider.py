import logging
from typing import Optional

import httpx

from providers.base import BaseLLMProvider, LLMMessage, LLMResult
from config.settings import settings

logger = logging.getLogger(__name__)


class OllamaLLMProvider(BaseLLMProvider):
    """
    Ollama — local open source LLM runner.
    Supports Llama, Mistral, Gemma, etc.
    """

    def __init__(self):
        self._base_url = settings.ollama_base_url
        self._model = settings.ollama_model
        self._temperature = settings.ollama_temperature
        self._max_tokens = settings.ollama_max_tokens

    def _format_messages(self, messages: list[LLMMessage]) -> list[dict]:
        """Convert LLMMessage dataclasses to Ollama-compatible dicts."""
        return [{"role": m.role, "content": m.content} for m in messages]

    async def chat(
        self,
        messages: list[LLMMessage],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResult:

        payload = {
            "model": self._model,
            "messages": self._format_messages(messages),
            "stream": False,
            "options": {
                "temperature": temperature or self._temperature,
                "num_predict": max_tokens or self._max_tokens,
            }
        }

        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                f"{self._base_url}/api/chat",
                json=payload,
            )
            response.raise_for_status()
            data = response.json()

        text = data["message"]["content"].strip()

        # Ollama returns token counts in eval_count / prompt_eval_count
        input_tokens = data.get("prompt_eval_count", None)
        output_tokens = data.get("eval_count", None)

        logger.info(f"Ollama response | in_tokens: {input_tokens} | out_tokens: {output_tokens}")

        return LLMResult(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model_used=self._model
        )

    async def health_check(self) -> bool:
        """Check if Ollama server is running and model is available."""
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(f"{self._base_url}/api/tags")
            if response.status_code != 200:
                return False
            models = [m["name"] for m in response.json().get("models", [])]
            available = any(self._model.split(":")[0] in m for m in models)
            if not available:
                logger.warning(f"Model '{self._model}' not found in Ollama. Run: ollama pull {self._model}")
            return available
        except Exception as e:
            logger.error(f"Ollama health check failed: {e}")
            return False