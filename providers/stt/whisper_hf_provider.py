import io
import logging
import asyncio
from typing import Optional

import torch
import numpy as np
import soundfile as sf

from providers.base import BaseSTTProvider, TranscriptionResult
from config.settings import settings

logger = logging.getLogger(__name__)

# Login to HuggingFace for gated models
from huggingface_hub import login
import os
hf_token = os.getenv("HUGGINGFACE_TOKEN", "")
if hf_token:
    login(token=hf_token, add_to_git_credential=False)

class WhisperHFSTTProvider(BaseSTTProvider):
    """
    Whisper large-v3 via HuggingFace Transformers.
    Runs fully local on GPU. Much faster than openai-whisper on GPU.
    Falls back to CPU if no GPU available.
    """

    MODEL_ID = "openai/whisper-large-v3"

    def __init__(self):
        self._model = None
        self._processor = None
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._dtype = torch.float16 if self._device == "cuda" else torch.float32
        logger.info(f"WhisperHF will use device: {self._device} dtype: {self._dtype}")

    def _load_model(self):
        if self._model is not None:
            return

        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

        logger.info(f"Loading {self.MODEL_ID}...")

        self._processor = AutoProcessor.from_pretrained(self.MODEL_ID)

        self._model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.MODEL_ID,
            dtype=self._dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
        ).to(self._device)

        # Use HF pipeline for easy inference
        self._pipeline = pipeline(
            "automatic-speech-recognition",
            model=self._model,
            tokenizer=self._processor.tokenizer,
            feature_extractor=self._processor.feature_extractor,
            torch_dtype=self._dtype,
            device=self._device,
        )

        logger.info(f"WhisperHF loaded on {self._device}")

    def _audio_bytes_to_numpy(self, audio_bytes: bytes) -> np.ndarray:
        """Convert audio bytes to float32 numpy array at 16kHz."""
        buffer = io.BytesIO(audio_bytes)
        audio_array, sample_rate = sf.read(buffer, dtype="float32")

        # Stereo to mono
        if audio_array.ndim > 1:
            audio_array = audio_array.mean(axis=1)

        # Resample to 16kHz if needed
        if sample_rate != 16000:
            import torchaudio
            waveform = torch.tensor(audio_array).unsqueeze(0)
            resampler = torchaudio.transforms.Resample(
                orig_freq=sample_rate,
                new_freq=16000
            )
            audio_array = resampler(waveform).squeeze(0).numpy()

        return audio_array

    async def transcribe(
        self,
        audio_bytes: bytes,
        sample_rate: int = 16000,
        language: Optional[str] = None,
    ) -> TranscriptionResult:

        self._load_model()

        def _run():
            audio_array = self._audio_bytes_to_numpy(audio_bytes)

            generate_kwargs = {
                "task": "transcribe",
                "temperature": 0.0,
            }
            if language:
                generate_kwargs["language"] = language

            result = self._pipeline(
                audio_array,
                generate_kwargs=generate_kwargs,
                return_timestamps=False,
            )
            return result["text"].strip()

        loop = asyncio.get_event_loop()
        text = await loop.run_in_executor(None, _run)

        logger.info(f"WhisperHF transcribed: '{text}'")

        return TranscriptionResult(
            text=text,
            confidence=None,
            language=language or "en"
        )

    async def health_check(self) -> bool:
        try:
            self._load_model()
            return self._model is not None
        except Exception as e:
            logger.error(f"WhisperHF health check failed: {e}")
            return False