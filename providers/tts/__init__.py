from config.settings import TTSProvider, settings
from providers.base import BaseTTSProvider


def get_tts_provider() -> BaseTTSProvider:
    if settings.tts_provider == TTSProvider.COQUI:
        from providers.tts.coqui_provider import CoquiTTSProvider
        return CoquiTTSProvider()
    elif settings.tts_provider == TTSProvider.ELEVENLABS:
        from providers.tts.elevenlabs_provider import ElevenLabsTTSProvider
        return ElevenLabsTTSProvider()
    elif settings.tts_provider == TTSProvider.OPENAI_TTS:
        from providers.tts.openai_tts_provider import OpenAITTSProvider
        return OpenAITTSProvider()
    elif settings.tts_provider == TTSProvider.ORPHEUS:
        from providers.tts.orpheus_provider import OrpheusTTSProvider
        return OrpheusTTSProvider()
    elif settings.tts_provider == TTSProvider.KOKORO:
        from providers.tts.kokoro_provider import KokoroTTSProvider
        return KokoroTTSProvider()
    else:
        raise ValueError(f"Unknown TTS provider: {settings.tts_provider}")