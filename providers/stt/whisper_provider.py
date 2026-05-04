import io
import asyncio
import logging
from typing import Optional

import torch
import whisper
import numpy as np
import soundfile as sf

from providers.base import BaseSTTProvider, TranscriptionResult
from config.settings import settings

logger = logging.getLogger(__name__)


class WhisperSTTProvider(BaseSTTProvider):
    """
    OpenAI Whisper — local, open source STT.
    Model is loaded once and reused across requests.
    """

    def __init__(self):
        self._model = None
        self._model_size = settings.whisper_model_size
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"WhisperSTT will use device: {self._device}")

    def _load_model(self):
        """Lazy load — only loads when first transcription is requested."""
        if self._model is None:
            logger.info(f"Loading Whisper model: {self._model_size}")
            self._model = whisper.load_model(self._model_size, device=self._device)
            logger.info("Whisper model loaded successfully")

    def _audio_bytes_to_numpy(self, audio_bytes: bytes, sample_rate: int) -> np.ndarray:
        """
        Convert raw audio bytes to float32 numpy array.
        Whisper expects float32 mono audio at 16kHz.
        """
        buffer = io.BytesIO(audio_bytes)
        audio_array, file_sample_rate = sf.read(buffer, dtype="float32")

        # Convert stereo to mono if needed
        if audio_array.ndim > 1:
            audio_array = audio_array.mean(axis=1)

        # Resample to 16kHz if needed
        if file_sample_rate != 16000:
            import torchaudio
            waveform = torch.tensor(audio_array).unsqueeze(0)
            resampler = torchaudio.transforms.Resample(
                orig_freq=file_sample_rate,
                new_freq=16000
            )
            audio_array = resampler(waveform).squeeze(0).numpy()

        return audio_array

    async def transcribe(
        self,
        audio_bytes: bytes,
        sample_rate: int = 16000,
        language: Optional[str] = None
    ) -> TranscriptionResult:
        """
        Transcribe audio bytes using Whisper.
        Runs in a thread pool to avoid blocking the event loop.
        """
        self._load_model()

        def _run_transcription():
            audio_array = self._audio_bytes_to_numpy(audio_bytes, sample_rate)

            options = {
                "fp16": self._device == "cuda",   # fp16 only on GPU
                "language": language,              # None = auto detect
                "task": "transcribe",
                "temperature": 0.0,               # deterministic transcription
                "best_of": 1,
                "beam_size": 5,
            }

            result = self._model.transcribe(audio_array, **options)
            return result

        # Run blocking whisper call in thread pool
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, _run_transcription)

        text = result["text"].strip()
        detected_language = result.get("language", language)

        logger.info(f"Transcribed: '{text}' | language: {detected_language}")

        return TranscriptionResult(
            text=text,
            confidence=None,       # Whisper doesn't return confidence scores
            language=detected_language
        )

    async def health_check(self) -> bool:
        """Check if Whisper model can be loaded."""
        try:
            self._load_model()
            return self._model is not None
        except Exception as e:
            logger.error(f"Whisper health check failed: {e}")
            return False