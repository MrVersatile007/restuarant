import asyncio
import logging
from typing import Optional

import torch

from providers.base import BaseLLMProvider, LLMMessage, LLMResult
from config.settings import settings
# Login to HuggingFace for gated models
from huggingface_hub import login
import os
hf_token = os.getenv("HUGGINGFACE_TOKEN", "")
if hf_token:
    login(token=hf_token, add_to_git_credential=False)

logger = logging.getLogger(__name__)


class TransformersLLMProvider(BaseLLMProvider):
    """
    Local LLM via HuggingFace Transformers + bitsandbytes 4-bit quantization.
    Runs Llama 3.1 8B or Mistral 7B fully locally on GPU.
    4-bit quantization keeps VRAM usage under 6GB.
    """

    def __init__(self):
        self._model = None
        self._tokenizer = None
        self._pipeline = None
        self._model_id = settings.transformers_model_id
        self._temperature = settings.transformers_temperature
        self._max_tokens = settings.transformers_max_tokens
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"TransformersLLM will use device: {self._device}")
        logger.info(f"Model: {self._model_id}")

    def _load_model(self):
        if self._model is not None:
            return

        # HuggingFace login for gated models
        import os
        from huggingface_hub import login
        if settings.huggingface_token:
            login(token=settings.huggingface_token, add_to_git_credential=False)
            logger.info("HuggingFace login successful")
        else:
            logger.warning("HUGGINGFACE_TOKEN not set — gated models will fail")

        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            pipeline,
        )

        logger.info(f"Loading {self._model_id} with 4-bit quantization...")

        self._tokenizer = AutoTokenizer.from_pretrained(
            self._model_id,
            trust_remote_code=True,
        )

        if self._device == "cuda":
            # 4-bit quantization for GPU — fits 8B model in ~6GB VRAM
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            self._model = AutoModelForCausalLM.from_pretrained(
                self._model_id,
                quantization_config=quantization_config,
                device_map="auto",
                trust_remote_code=True,
            )
        else:
            # CPU fallback — no quantization
            logger.warning("No GPU found — running LLM on CPU, this will be slow")
            self._model = AutoModelForCausalLM.from_pretrained(
                self._model_id,
                torch_dtype=torch.float32,
                device_map="auto",
                trust_remote_code=True,
            )

        self._pipeline = pipeline(
            "text-generation",
            model=self._model,
            tokenizer=self._tokenizer,
            device_map="auto",
        )

        logger.info(f"TransformersLLM loaded: {self._model_id}")

    def _build_prompt(self, messages: list[LLMMessage]) -> str:
        """
        Build chat prompt using the tokenizer's chat template.
        Works with Llama 3.1, Mistral, Qwen and most modern models.
        """
        chat_messages = []
        for m in messages:
            chat_messages.append({
                "role": m.role,
                "content": m.content
            })

        # Use tokenizer's built-in chat template
        prompt = self._tokenizer.apply_chat_template(
            chat_messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        return prompt

    async def chat(
        self,
        messages: list[LLMMessage],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResult:

        self._load_model()

        def _run():
            prompt = self._build_prompt(messages)

            outputs = self._pipeline(
                prompt,
                max_new_tokens=max_tokens or self._max_tokens,
                temperature=temperature or self._temperature,
                do_sample=True,
                top_p=0.9,
                repetition_penalty=1.1,
                return_full_text=False,   # only return new tokens
                pad_token_id=self._tokenizer.eos_token_id,
            )

            text = outputs[0]["generated_text"].strip()
            return text

        loop = asyncio.get_event_loop()
        text = await loop.run_in_executor(None, _run)

        logger.info(f"TransformersLLM response: '{text[:100]}'")

        # Count tokens for monitoring
        input_tokens = sum(
            len(self._tokenizer.encode(m.content))
            for m in messages
        )

        return LLMResult(
            text=text,
            input_tokens=input_tokens,
            output_tokens=len(self._tokenizer.encode(text)),
            model_used=self._model_id,
        )

    async def health_check(self) -> bool:
        try:
            self._load_model()
            return self._model is not None
        except Exception as e:
            logger.error(f"TransformersLLM health check failed: {e}")
            return False