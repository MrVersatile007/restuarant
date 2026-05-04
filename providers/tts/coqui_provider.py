import io
import asyncio
import logging
import tempfile
import os
from typing import Optional

from providers.base import BaseTTSProvider, TTSResult
from config.settings import settings

logger = logging.getLogger(__name__)


class CoquiTTSProvider(BaseTTSProvider):
    """
    Coqui TTS — local, open source text-to-speech.
    Model is loaded once and reused across requests.
    """

    def __init__(self):
        self._model = None
        self._model_name = settings.coqui_model_name

    def _load_model(self):
        """Lazy load — only loads when first synthesis is requested."""
        if self._model is None:
            from TTS.api import TTS
            logger.info(f"Loading Coqui TTS model: {self._model_name}")
            self._model = TTS(model_name=self._model_name, progress_bar=False)
            logger.info("Coqui TTS model loaded successfully")

    async def synthesize(
        self,
        text: str,
        voice_id: Optional[str] = None,   # not used in Coqui single-speaker models
    ) -> TTSResult:
        """
        Synthesize text to speech using Coqui TTS.
        Writes to a temp wav file then reads back as bytes.
        """
        self._load_model()

        def _run_synthesis():
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = tmp.name

            self._model.tts_to_file(text=text, file_path=tmp_path)

            with open(tmp_path, "rb") as f:
                audio_bytes = f.read()

            os.unlink(tmp_path)   # clean up temp file
            return audio_bytes

        loop = asyncio.get_event_loop()
        audio_bytes = await loop.run_in_executor(None, _run_synthesis)

        logger.info(f"Coqui TTS synthesized {len(audio_bytes)} bytes for: '{text[:50]}...'")

        return TTSResult(
            audio_bytes=audio_bytes,
            sample_rate=22050,    # Coqui default
            format="wav"
        )

    async def health_check(self) -> bool:
        try:
            self._load_model()
            return self._model is not None
        except Exception as e:
            logger.error(f"Coqui TTS health check failed: {e}")
            return False