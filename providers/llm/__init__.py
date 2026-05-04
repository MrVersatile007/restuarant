from config.settings import LLMProvider, settings
from providers.base import BaseLLMProvider


def get_llm_provider() -> BaseLLMProvider:
    if settings.llm_provider == LLMProvider.OLLAMA:
        from providers.llm.ollama_provider import OllamaLLMProvider
        return OllamaLLMProvider()
    elif settings.llm_provider == LLMProvider.CLAUDE:
        from providers.llm.claude_provider import ClaudeLLMProvider
        return ClaudeLLMProvider()
    elif settings.llm_provider == LLMProvider.OPENAI:
        from providers.llm.openai_provider import OpenAILLMProvider
        return OpenAILLMProvider()
    elif settings.llm_provider == LLMProvider.HUGGINGFACE:
        from providers.llm.huggingface_provider import HuggingFaceLLMProvider
        return HuggingFaceLLMProvider()
    elif settings.llm_provider == LLMProvider.GROQ:
        from providers.llm.groq_provider import GroqLLMProvider
        return GroqLLMProvider()
    elif settings.llm_provider == LLMProvider.TRANSFORMERS:
        from providers.llm.transformers_provider import TransformersLLMProvider
        return TransformersLLMProvider()
    else:
        raise ValueError(f"Unknown LLM provider: {settings.llm_provider}")