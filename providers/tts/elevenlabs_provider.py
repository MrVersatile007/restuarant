import logging
from typing import Optional

import httpx

from providers.base import BaseTTSProvider, TTSResult
from config.settings import settings

logger = logging.getLogger(__name__)


class ElevenLabsTTSProvider(BaseTTSProvider):
    """
    ElevenLabs — cloud API TTS.
    Drop-in swap via TTS_PROVIDER=elevenlabs in .env
    """

    BASE_URL = "https://api.elevenlabs.io/v1"

    def __init__(self):
        if not settings.elevenlabs_api_key:
            raise ValueError("ELEVENLABS_API_KEY is not set in .env")
        self._api_key = settings.elevenlabs_api_key
        self._voice_id = settings.elevenlabs_voice_id or "21m00Tcm4TlvDq8ikWAM"  # default Rachel voice

    async def synthesize(
        self,
        text: str,
        voice_id: Optional[str] = None,
    ) -> TTSResult:

        voice = voice_id or self._voice_id

        payload = {
            "text": text,
            "model_id": "eleven_monolingual_v1",
            "voice_settings": {
                "stability": 0.5,
                "similarity_boost": 0.75,
            }
        }

        headers = {
            "xi-api-key": self._api_key,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
        }

        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                f"{self.BASE_URL}/text-to-speech/{voice}",
                json=payload,
                headers=headers,
            )
            response.raise_for_status()
            audio_bytes = response.content

        logger.info(f"ElevenLabs synthesized {len(audio_bytes)} bytes")

        return TTSResult(
            audio_bytes=audio_bytes,
            sample_rate=44100,
            format="mp3"
        )

    async def health_check(self) -> bool:
        try:
            headers = {"xi-api-key": self._api_key}
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(
                    f"{self.BASE_URL}/user",
                    headers=headers
                )
            return response.status_code == 200
        except Exception as e:
            logger.error(f"ElevenLabs health check failed: {e}")
            return False