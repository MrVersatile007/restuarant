import logging
from typing import Optional

import httpx

from providers.base import BaseSTTProvider, TranscriptionResult
from config.settings import settings

logger = logging.getLogger(__name__)


class DeepgramSTTProvider(BaseSTTProvider):
    """
    Deepgram Nova-3 — cloud API STT.
    Drop-in swap for Whisper via .env STT_PROVIDER=deepgram
    """

    DEEPGRAM_URL = "https://api.deepgram.com/v1/listen"

    def __init__(self):
        self._api_key = settings.deepgram_api_key
        if not self._api_key:
            raise ValueError("DEEPGRAM_API_KEY is not set in .env")

    async def transcribe(
        self,
        audio_bytes: bytes,
        sample_rate: int = 16000,
        language: Optional[str] = None
    ) -> TranscriptionResult:

        params = {
            "model": "nova-3",
            "smart_format": "true",
            "punctuate": "true",
            "language": language or "en",
        }

        headers = {
            "Authorization": f"Token {self._api_key}",
            "Content-Type": "audio/wav",
        }

        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                self.DEEPGRAM_URL,
                params=params,
                headers=headers,
                content=audio_bytes,
            )
            response.raise_for_status()
            data = response.json()

        channel = data["results"]["channels"][0]
        alternative = channel["alternatives"][0]

        text = alternative["transcript"].strip()
        confidence = alternative.get("confidence", None)

        logger.info(f"Deepgram transcribed: '{text}' | confidence: {confidence}")

        return TranscriptionResult(
            text=text,
            confidence=confidence,
            language=language or "en"
        )

    async def health_check(self) -> bool:
        """Ping Deepgram with a minimal request to verify API key."""
        try:
            headers = {"Authorization": f"Token {self._api_key}"}
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(
                    "https://api.deepgram.com/v1/projects",
                    headers=headers
                )
            return response.status_code == 200
        except Exception as e:
            logger.error(f"Deepgram health check failed: {e}")
            return False