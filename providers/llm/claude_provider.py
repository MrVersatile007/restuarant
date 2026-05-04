import logging
from typing import Optional

import anthropic

from providers.base import BaseLLMProvider, LLMMessage, LLMResult
from config.settings import settings

logger = logging.getLogger(__name__)


class ClaudeLLMProvider(BaseLLMProvider):
    """
    Anthropic Claude — cloud API LLM.
    Drop-in swap via LLM_PROVIDER=claude in .env
    """

    def __init__(self):
        if not settings.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY is not set in .env")
        self._client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)
        self._model = settings.claude_model

    def _split_messages(self, messages: list[LLMMessage]):
        """
        Claude API separates system prompt from conversation messages.
        Extract system message and return remaining messages.
        """
        system_prompt = ""
        conversation = []
        for m in messages:
            if m.role == "system":
                system_prompt += m.content + "\n"
            else:
                conversation.append({"role": m.role, "content": m.content})
        return system_prompt.strip(), conversation

    async def chat(
        self,
        messages: list[LLMMessage],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResult:

        system_prompt, conversation = self._split_messages(messages)

        response = await self._client.messages.create(
            model=self._model,
            max_tokens=max_tokens or settings.ollama_max_tokens,
            temperature=temperature or settings.ollama_temperature,
            system=system_prompt,
            messages=conversation,
        )

        text = response.content[0].text.strip()
        input_tokens = response.usage.input_tokens
        output_tokens = response.usage.output_tokens

        logger.info(f"Claude response | in_tokens: {input_tokens} | out_tokens: {output_tokens}")

        return LLMResult(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model_used=self._model
        )

    async def health_check(self) -> bool:
        try:
            response = await self._client.messages.create(
                model=self._model,
                max_tokens=10,
                messages=[{"role": "user", "content": "hi"}]
            )
            return response is not None
        except Exception as e:
            logger.error(f"Claude health check failed: {e}")
            return False