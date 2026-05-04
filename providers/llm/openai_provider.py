import logging
from typing import Optional

from openai import AsyncOpenAI

from providers.base import BaseLLMProvider, LLMMessage, LLMResult
from config.settings import settings

logger = logging.getLogger(__name__)


class OpenAILLMProvider(BaseLLMProvider):
    """
    OpenAI GPT — cloud API LLM.
    Drop-in swap via LLM_PROVIDER=openai in .env
    """

    def __init__(self):
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is not set in .env")
        self._client = AsyncOpenAI(api_key=settings.openai_api_key)
        self._model = settings.openai_model
        self._temperature = settings.openai_temperature

    def _format_messages(self, messages: list[LLMMessage]) -> list[dict]:
        return [{"role": m.role, "content": m.content} for m in messages]

    async def chat(
        self,
        messages: list[LLMMessage],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResult:

        response = await self._client.chat.completions.create(
            model=self._model,
            messages=self._format_messages(messages),
            temperature=temperature or self._temperature,
            max_tokens=max_tokens or settings.ollama_max_tokens,
        )

        text = response.choices[0].message.content.strip()
        input_tokens = response.usage.prompt_tokens
        output_tokens = response.usage.completion_tokens

        logger.info(f"OpenAI response | in_tokens: {input_tokens} | out_tokens: {output_tokens}")

        return LLMResult(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model_used=self._model
        )

    async def health_check(self) -> bool:
        try:
            response = await self._client.chat.completions.create(
                model=self._model,
                max_tokens=5,
                messages=[{"role": "user", "content": "hi"}]
            )
            return response is not None
        except Exception as e:
            logger.error(f"OpenAI health check failed: {e}")
            return False