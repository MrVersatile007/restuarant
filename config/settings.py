from pydantic_settings import BaseSettings
from pydantic import Field
from enum import Enum
from dotenv import load_dotenv

load_dotenv()


class STTProvider(str, Enum):
    WHISPER = "whisper"
    DEEPGRAM = "deepgram"
    WHISPER_HF = "whisper_hf"


class LLMProvider(str, Enum):
    OLLAMA = "ollama"
    CLAUDE = "claude"
    OPENAI = "openai"
    HUGGINGFACE = "huggingface"
    GROQ = "groq"
    TRANSFORMERS = "transformers"


class TTSProvider(str, Enum):
    COQUI = "coqui"
    ELEVENLABS = "elevenlabs"
    OPENAI_TTS = "openai_tts"
    ORPHEUS = "orpheus"  
    KOKORO = "kokoro"


class Settings(BaseSettings):

    # --- Provider Selection ---
    stt_provider: STTProvider = Field(default=STTProvider.WHISPER)
    llm_provider: LLMProvider = Field(default=LLMProvider.OLLAMA)
    tts_provider: TTSProvider = Field(default=TTSProvider.COQUI)

    # --- Groq Config ---
    groq_api_key: str = Field(default="")
    groq_model: str = Field(default="llama-3.1-8b-instant")
    groq_temperature: float = Field(default=0.3)
    groq_max_tokens: int = Field(default=512)

    # --- HuggingFace Config ---
    huggingface_api_key: str = Field(default="")
    # --- HuggingFace Auth ---
    huggingface_token: str = Field(default="")
    huggingface_model: str = Field(default="mistralai/Mistral-7B-Instruct-v0.3")
    huggingface_temperature: float = Field(default=0.3)
    huggingface_max_tokens: int = Field(default=512)

    # --- STT Config ---
    whisper_model_size: str = Field(default="base")        # tiny, base, small, medium, large
    deepgram_api_key: str = Field(default="")

    # --- LLM Config ---
    ollama_base_url: str = Field(default="http://localhost:11434")
    ollama_model: str = Field(default="llama3.1:8b")
    ollama_temperature: float = Field(default=0.3)         # low = less hallucination
    ollama_max_tokens: int = Field(default=512)

    anthropic_api_key: str = Field(default="")
    claude_model: str = Field(default="claude-haiku-4-5-20251001")  # cheap + fast for prod

    openai_api_key: str = Field(default="")
    openai_model: str = Field(default="gpt-4o-mini")
    openai_temperature: float = Field(default=0.3)

    transformers_model_id: str = Field(default="meta-llama/Llama-3.1-8B-Instruct")
    transformers_temperature: float = Field(default=0.3)
    transformers_max_tokens: int = Field(default=512)

    # --- TTS Config ---
    # coqui_model_name: str = Field(default="tts_models/en/ljspeech/tacotron2-DDC") #-- This is very robotic
    coqui_model_name: str = Field(default="tts_models/en/vctk/vits") #-- This sounds more natural
    elevenlabs_api_key: str = Field(default="")
    elevenlabs_voice_id: str = Field(default="")
    openai_tts_voice: str = Field(default="nova")          # alloy, echo, fable, onyx, nova, shimmer
    # orpheus_voice: str = Field(default="tara")   # tara, leah, jess, leo, dan, mia, zac, zoe
    orpheus_voice: str = Field(default="hannah")

    kokoro_voice: str = Field(default="af_heart")
    kokoro_lang: str = Field(default="en-us")

    # --- Session Config ---
    max_history_turns: int = Field(default=10)             # sliding window — controls token cost
    session_ttl_seconds: int = Field(default=3600)         # 1 hour

    # --- Restaurant Config ---
    restaurant_profiles_dir: str = Field(default="restaurant/profiles")

    # --- Audio Config ---
    audio_sample_rate: int = Field(default=16000)
    audio_output_dir: str = Field(default="audio_output")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


# Singleton
settings = Settings()