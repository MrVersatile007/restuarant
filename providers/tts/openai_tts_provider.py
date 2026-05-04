import logging
from typing import Optional

from openai import AsyncOpenAI

from providers.base import BaseTTSProvider, TTSResult
from config.settings import settings

logger = logging.getLogger(__name__)


class OpenAITTSProvider(BaseTTSProvider):
    """
    OpenAI TTS — cloud API text-to-speech.
    Drop-in swap via TTS_PROVIDER=openai_tts in .env
    """

    def __init__(self):
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is not set in .env")
        self._client = AsyncOpenAI(api_key=settings.openai_api_key)
        self._voice = settings.openai_tts_voice

    async def synthesize(
        self,
        text: str,
        voice_id: Optional[str] = None,
    ) -> TTSResult:

        voice = voice_id or self._voice

        response = await self._client.audio.speech.create(
            model="tts-1",
            voice=voice,
            input=text,
            response_format="wav",
        )

        audio_bytes = response.content
        logger.info(f"OpenAI TTS synthesized {len(audio_bytes)} bytes")

        return TTSResult(
            audio_bytes=audio_bytes,
            sample_rate=24000,
            format="wav"
        )

    async def health_check(self) -> bool:
        try:
            response = await self._client.audio.speech.create(
                model="tts-1",
                voice=self._voice,
                input="test",
                response_format="wav",
            )
            return response is not None
        except Exception as e:
            logger.error(f"OpenAI TTS health check failed: {e}")
            return False