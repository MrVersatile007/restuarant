import io
import asyncio
import logging
import struct
from typing import Optional

import numpy as np

from providers.base import BaseTTSProvider, TTSResult
from config.settings import settings

logger = logging.getLogger(__name__)


class KokoroTTSProvider(BaseTTSProvider):
    """
    Kokoro TTS — high quality local text-to-speech.
    Very natural sounding, ~1GB RAM, runs on CPU or GPU.
    Much better quality than Coqui Tacotron2.
    Voices: af_heart, af_bella, af_sarah, am_adam, am_michael,
            bf_emma, bf_isabella, bm_george, bm_lewis
    """

    def __init__(self):
        self._pipeline = None
        self._voice = getattr(settings, 'kokoro_voice', 'af_heart')
        self._lang = getattr(settings, 'kokoro_lang', 'en-us')

    def _load_model(self):
        if self._pipeline is not None:
            return
        from kokoro import KPipeline
        logger.info("Loading Kokoro TTS...")
        self._pipeline = KPipeline(lang_code='a')  # 'a' = American English
        logger.info("Kokoro TTS loaded")

    def _samples_to_wav(
        self,
        samples: np.ndarray,
        sample_rate: int = 24000
    ) -> bytes:
        """Convert float32 audio samples to WAV bytes."""
        # Normalize
        if samples.max() > 1.0 or samples.min() < -1.0:
            samples = samples / np.abs(samples).max()

        pcm = (samples * 32767).astype(np.int16)
        pcm_bytes = pcm.tobytes()

        num_samples = len(pcm)
        num_channels = 1
        bits_per_sample = 16
        byte_rate = sample_rate * num_channels * bits_per_sample // 8
        block_align = num_channels * bits_per_sample // 8
        data_size = num_samples * block_align
        chunk_size = 36 + data_size

        header = struct.pack(
            '<4sI4s4sIHHIIHH4sI',
            b'RIFF', chunk_size, b'WAVE',
            b'fmt ', 16, 1,
            num_channels, sample_rate, byte_rate,
            block_align, bits_per_sample,
            b'data', data_size
        )
        return header + pcm_bytes

    async def synthesize(
        self,
        text: str,
        voice_id: Optional[str] = None,
    ) -> TTSResult:

        self._load_model()
        voice = voice_id or self._voice

        def _run():
            all_samples = []
            # Kokoro returns a generator of audio chunks
            generator = self._pipeline(
                text,
                voice=voice,
                speed=1.0,
                split_pattern=r'[.!?,]+'
            )
            for _, _, audio in generator:
                if audio is not None:
                    all_samples.append(audio)

            if not all_samples:
                return np.zeros(24000, dtype=np.float32)

            return np.concatenate(all_samples)

        loop = asyncio.get_event_loop()
        samples = await loop.run_in_executor(None, _run)

        wav_bytes = self._samples_to_wav(samples, sample_rate=24000)
        logger.info(f"Kokoro TTS: {len(wav_bytes)} bytes for '{text[:50]}'")

        return TTSResult(
            audio_bytes=wav_bytes,
            sample_rate=24000,
            format="wav"
        )

    async def health_check(self) -> bool:
        try:
            self._load_model()
            return self._pipeline is not None
        except Exception as e:
            logger.error(f"Kokoro health check failed: {e}")
            return False