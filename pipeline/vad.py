import logging
import numpy as np
from typing import Optional

logger = logging.getLogger(__name__)


class VoiceActivityDetector:
    """
    Silero VAD with improved sensitivity and debouncing.
    """
    SPEECH_THRESHOLD = 0.65       # raise from 0.6
    MIN_SPEECH_DURATION = 0.8     # raise from 0.5
    MIN_AUDIO_BYTES = 12000       # raise from 8000
    SILENCE_DURATION = 1.5        # raise from 1.2
    SAMPLE_RATE = 16000
    CHUNK_SIZE = 512
    # SPEECH_THRESHOLD = 0.6        # raised from 0.5 — less false positives
    # SILENCE_DURATION = 1.2        # raised from 0.8 — wait longer before cutting
    # MIN_SPEECH_DURATION = 0.5     # ignore speech shorter than this (filters noise)
    # MIN_AUDIO_BYTES = 8000        # minimum bytes before we attempt transcription

    def __init__(self):
        self._model = None
        self._speech_started = False
        self._silence_chunks = 0
        self._speech_chunks = 0   # track how long speech has been going
        self._silence_chunks_threshold = int(
            self.SILENCE_DURATION * self.SAMPLE_RATE / self.CHUNK_SIZE
        )
        self._min_speech_chunks = int(
            self.MIN_SPEECH_DURATION * self.SAMPLE_RATE / self.CHUNK_SIZE
        )

    def _load_model(self):
        if self._model is None:
            import torch
            from silero_vad import load_silero_vad
            logger.info("Loading Silero VAD model...")
            self._model = load_silero_vad()
            logger.info("Silero VAD loaded")

    def _audio_bytes_to_tensor(self, audio_bytes: bytes):
        import torch
        audio_array = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32)
        audio_array /= 32768.0
        return torch.tensor(audio_array)

    def process_chunk(self, audio_bytes: bytes) -> dict:
        self._load_model()

        import torch
        tensor = self._audio_bytes_to_tensor(audio_bytes)

        if len(tensor) < self.CHUNK_SIZE:
            tensor = torch.nn.functional.pad(
                tensor, (0, self.CHUNK_SIZE - len(tensor))
            )
        else:
            tensor = tensor[:self.CHUNK_SIZE]

        with torch.no_grad():
            speech_prob = self._model(tensor, self.SAMPLE_RATE).item()

        is_speech = speech_prob >= self.SPEECH_THRESHOLD
        speech_started = False
        speech_ended = False

        # Debug log every chunk
        logger.debug(
            f"VAD chunk | prob={speech_prob:.3f} | "
            f"is_speech={is_speech} | "
            f"speech_chunks={self._speech_chunks} | "
            f"silence_chunks={self._silence_chunks} | "
            f"threshold={self._silence_chunks_threshold}"
        )

        if is_speech:
            self._silence_chunks = 0
            self._speech_chunks += 1
            if not self._speech_started:
                self._speech_started = True
                speech_started = True
                logger.debug(f"VAD: speech started (prob={speech_prob:.2f})")
        else:
            if self._speech_started:
                self._silence_chunks += 1
                if self._silence_chunks >= self._silence_chunks_threshold:
                    # Only fire speech_ended if we had enough speech
                    if self._speech_chunks >= self._min_speech_chunks:
                        speech_ended = True
                        logger.debug(
                            f"VAD: speech ended "
                            f"(chunks={self._speech_chunks}, "
                            f"silence={self._silence_chunks})"
                        )
                    else:
                        logger.debug(
                            f"VAD: ignoring short noise "
                            f"(chunks={self._speech_chunks})"
                        )
                    self._speech_started = False
                    self._silence_chunks = 0
                    self._speech_chunks = 0

        return {
            "speech_prob": speech_prob,
            "is_speech": is_speech,
            "speech_started": speech_started,
            "speech_ended": speech_ended,
        }

    def reset(self):
        self._speech_started = False
        self._silence_chunks = 0
        self._speech_chunks = 0