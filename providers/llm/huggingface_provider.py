import logging
from typing import Optional

import httpx

from providers.base import BaseLLMProvider, LLMMessage, LLMResult
from config.settings import settings

logger = logging.getLogger(__name__)


class HuggingFaceLLMProvider(BaseLLMProvider):
    """
    HuggingFace Serverless Inference API v2.
    Uses the new router endpoint that actually works.
    Best for: Qwen, Phi, SmolLM and other supported models.
    """

    def __init__(self):
        if not settings.huggingface_api_key:
            raise ValueError("HUGGINGFACE_API_KEY is not set in .env")
        self._api_key = settings.huggingface_api_key
        self._model = settings.huggingface_model
        self._temperature = settings.huggingface_temperature
        self._max_tokens = settings.huggingface_max_tokens
        # New HF inference URL
        self._base_url = f"https://api-inference.huggingface.co/v1/chat/completions"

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
            "stream": False,
        }

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                self._base_url,
                json=payload,
                headers=headers,
            )

            if response.status_code == 422:
                raise RuntimeError(f"Model '{self._model}' not supported. Check https://huggingface.co/models?inference=warm")

            response.raise_for_status()
            data = response.json()

        text = data["choices"][0]["message"]["content"].strip()
        input_tokens = data.get("usage", {}).get("prompt_tokens", None)
        output_tokens = data.get("usage", {}).get("completion_tokens", None)

        logger.info(f"HuggingFace response: '{text[:100]}'")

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
                r = await client.get(
                    "https://huggingface.co/api/whoami",
                    headers=headers
                )
            return r.status_code == 200
        except Exception as e:
            logger.error(f"HuggingFace health check failed: {e}")
            return False