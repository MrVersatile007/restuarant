import logging
from typing import Optional

import httpx

from providers.base import BaseLLMProvider, LLMMessage, LLMResult
from config.settings import settings

logger = logging.getLogger(__name__)


class GroqLLMProvider(BaseLLMProvider):
    """
    Groq Cloud API — free, extremely fast inference.
    Supports Llama 3.1 8B, 70B, Mixtral and more.
    Drop-in swap via LLM_PROVIDER=groq in .env
    """

    BASE_URL = "https://api.groq.com/openai/v1"

    def __init__(self):
        if not settings.groq_api_key:
            raise ValueError("GROQ_API_KEY is not set in .env")
        self._api_key = settings.groq_api_key
        self._model = settings.groq_model
        self._temperature = settings.groq_temperature
        self._max_tokens = settings.groq_max_tokens

    def _format_messages(self, messages: list[LLMMessage]) -> list[dict]:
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
            "temperature": temperature or self._temperature,
            "max_tokens": max_tokens or self._max_tokens,
        }

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                f"{self.BASE_URL}/chat/completions",
                json=payload,
                headers=headers,
            )
            response.raise_for_status()
            data = response.json()

        text = data["choices"][0]["message"]["content"].strip()
        input_tokens = data["usage"]["prompt_tokens"]
        output_tokens = data["usage"]["completion_tokens"]

        logger.info(f"Groq response | in_tokens: {input_tokens} | out_tokens: {output_tokens}")

        return LLMResult(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model_used=self._model
        )

    async def health_check(self) -> bool:
        try:
            headers = {"Authorization": f"Bearer {self._api_key}"}
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(
                    f"{self.BASE_URL}/models",
                    headers=headers,
                )
            return response.status_code == 200
        except Exception as e:
            logger.error(f"Groq health check failed: {e}")
            return False