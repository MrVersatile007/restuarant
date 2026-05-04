from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


# ─────────────────────────────────────────
# Shared Data Models
# ─────────────────────────────────────────

@dataclass
class TranscriptionResult:
    text: str                        # transcribed text from audio
    confidence: Optional[float]      # 0.0 - 1.0, None if provider doesn't support
    language: Optional[str]          # detected language code e.g. "en"


@dataclass
class LLMMessage:
    role: str                        # "system" | "user" | "assistant"
    content: str


@dataclass
class LLMResult:
    text: str                        # model response text
    input_tokens: Optional[int]      # for cost tracking
    output_tokens: Optional[int]     # for cost tracking
    model_used: str                  # which model actually ran


@dataclass
class TTSResult:
    audio_bytes: bytes               # raw audio data
    sample_rate: int                 # e.g. 16000, 22050
    format: str                      # "wav" | "mp3" | "ogg"


# ─────────────────────────────────────────
# Abstract Base Classes
# ─────────────────────────────────────────

class BaseSTTProvider(ABC):
    """
    Speech-to-Text provider interface.
    All STT providers must implement this.
    """

    @abstractmethod
    async def transcribe(
        self,
        audio_bytes: bytes,
        sample_rate: int = 16000,
        language: Optional[str] = None
    ) -> TranscriptionResult:
        """
        Transcribe raw audio bytes to text.

        Args:
            audio_bytes: Raw audio data (wav/mp3/ogg)
            sample_rate: Audio sample rate in Hz
            language: Optional hint for transcription language

        Returns:
            TranscriptionResult with text and metadata
        """
        pass

    @abstractmethod
    async def health_check(self) -> bool:
        """Returns True if provider is reachable and ready."""
        pass


class BaseLLMProvider(ABC):
    """
    Large Language Model provider interface.
    All LLM providers must implement this.
    """

    @abstractmethod
    async def chat(
        self,
        messages: list[LLMMessage],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResult:
        """
        Send a conversation to the LLM and get a response.

        Args:
            messages: Full conversation history including system prompt
            temperature: Override default temperature if needed
            max_tokens: Override default max tokens if needed

        Returns:
            LLMResult with response text and token usage
        """
        pass

    @abstractmethod
    async def health_check(self) -> bool:
        """Returns True if provider is reachable and ready."""
        pass


class BaseTTSProvider(ABC):
    """
    Text-to-Speech provider interface.
    All TTS providers must implement this.
    """

    @abstractmethod
    async def synthesize(
        self,
        text: str,
        voice_id: Optional[str] = None,
    ) -> TTSResult:
        """
        Convert text to speech audio.

        Args:
            text: Text to convert to speech
            voice_id: Optional voice identifier (provider-specific)

        Returns:
            TTSResult with audio bytes and metadata
        """
        pass

    @abstractmethod
    async def health_check(self) -> bool:
        """Returns True if provider is reachable and ready."""
        pass