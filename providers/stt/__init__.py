from config.settings import STTProvider, settings
from providers.base import BaseSTTProvider


def get_stt_provider() -> BaseSTTProvider:
    if settings.stt_provider == STTProvider.WHISPER:
        from providers.stt.whisper_provider import WhisperSTTProvider
        return WhisperSTTProvider()
    elif settings.stt_provider == STTProvider.WHISPER_HF:
        from providers.stt.whisper_hf_provider import WhisperHFSTTProvider
        return WhisperHFSTTProvider()
    elif settings.stt_provider == STTProvider.DEEPGRAM:
        from providers.stt.deepgram_provider import DeepgramSTTProvider
        return DeepgramSTTProvider()
    else:
        raise ValueError(f"Unknown STT provider: {settings.stt_provider}")