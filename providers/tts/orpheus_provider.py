import asyncio
import logging
from typing import Optional

import httpx

from providers.base import BaseTTSProvider, TTSResult
from config.settings import settings

logger = logging.getLogger(__name__)


class OrpheusTTSProvider(BaseTTSProvider):

    VALID_VOICES = ["autumn", "diana", "hannah", "austin", "daniel", "troy"]
    DEFAULT_VOICE = "hannah"
    MAX_RETRIES = 3
    RETRY_DELAYS = [2, 5, 10]     # seconds between retries

    def __init__(self):
        if not settings.groq_api_key:
            raise ValueError("GROQ_API_KEY is not set in .env")
        self._api_key = settings.groq_api_key
        self._voice = getattr(settings, 'orpheus_voice', self.DEFAULT_VOICE)
        if self._voice not in self.VALID_VOICES:
            self._voice = self.DEFAULT_VOICE

    async def synthesize(
        self,
        text: str,
        voice_id: Optional[str] = None,
    ) -> TTSResult:

        voice = voice_id or self._voice
        if voice not in self.VALID_VOICES:
            voice = self.DEFAULT_VOICE

        # Truncate very long texts to stay within limits
        if len(text) > 500:
            text = text[:500] + "..."

        payload = {
            "model": "canopylabs/orpheus-v1-english",
            "input": text,
            "voice": voice,
            "response_format": "wav",
        }

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        last_error = None

        for attempt in range(self.MAX_RETRIES):
            try:
                async with httpx.AsyncClient(timeout=60.0) as client:
                    response = await client.post(
                        "https://api.groq.com/openai/v1/audio/speech",
                        json=payload,
                        headers=headers,
                    )

                    if response.status_code == 429:
                        # Extract retry-after header if present
                        retry_after = int(
                            response.headers.get("retry-after",
                            self.RETRY_DELAYS[attempt])
                        )
                        logger.warning(
                            f"Orpheus rate limited — "
                            f"waiting {retry_after}s "
                            f"(attempt {attempt + 1}/{self.MAX_RETRIES})"
                        )
                        await asyncio.sleep(retry_after)
                        continue

                    response.raise_for_status()
                    audio_bytes = response.content

                    logger.info(
                        f"Orpheus TTS: {len(audio_bytes)} bytes "
                        f"for '{text[:50]}'"
                    )

                    return TTSResult(
                        audio_bytes=audio_bytes,
                        sample_rate=24000,
                        format="wav"
                    )

            except httpx.HTTPStatusError as e:
                last_error = e
                if attempt < self.MAX_RETRIES - 1:
                    delay = self.RETRY_DELAYS[attempt]
                    logger.warning(f"Orpheus error {e.response.status_code} — retrying in {delay}s")
                    await asyncio.sleep(delay)
                else:
                    raise

            except Exception as e:
                last_error = e
                if attempt < self.MAX_RETRIES - 1:
                    delay = self.RETRY_DELAYS[attempt]
                    logger.warning(f"Orpheus error — retrying in {delay}s: {e}")
                    await asyncio.sleep(delay)
                else:
                    raise

        raise RuntimeError(f"Orpheus TTS failed after {self.MAX_RETRIES} attempts: {last_error}")

    async def health_check(self) -> bool:
        try:
            headers = {"Authorization": f"Bearer {self._api_key}"}
            async with httpx.AsyncClient(timeout=10.0) as client:
                r = await client.get(
                    "https://api.groq.com/openai/v1/models",
                    headers=headers
                )
            models = [m["id"] for m in r.json().get("data", [])]
            return "canopylabs/orpheus-v1-english" in models
        except Exception as e:
            logger.error(f"Orpheus health check failed: {e}")
            return False