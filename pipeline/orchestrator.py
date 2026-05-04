import json
import re
import logging
import os
from typing import Optional, AsyncGenerator

from providers.stt import get_stt_provider
from providers.llm import get_llm_provider
from providers.tts import get_tts_provider
from providers.base import BaseSTTProvider, BaseLLMProvider, BaseTTSProvider
from pipeline.session import session_manager, ConversationSession
from restaurant.loader import restaurant_loader
from config.settings import settings

logger = logging.getLogger(__name__)


class PipelineOrchestrator:
    """
    Core pipeline: STT -> LLM -> TTS
    Manages the full conversation flow for a restaurant phone agent.
    Providers are lazy-loaded singletons — not reinstantiated per request.
    """

    def __init__(self):
        self._stt: Optional[BaseSTTProvider] = None
        self._llm: Optional[BaseLLMProvider] = None
        self._tts: Optional[BaseTTSProvider] = None

        # Ensure audio output directory exists
        os.makedirs(settings.audio_output_dir, exist_ok=True)

    # ─────────────────────────────────────────
    # Provider Access (lazy singletons)
    # ─────────────────────────────────────────

    @property
    def stt(self) -> BaseSTTProvider:
        if self._stt is None:
            self._stt = get_stt_provider()
        return self._stt

    @property
    def llm(self) -> BaseLLMProvider:
        if self._llm is None:
            self._llm = get_llm_provider()
        return self._llm

    @property
    def tts(self) -> BaseTTSProvider:
        if self._tts is None:
            self._tts = get_tts_provider()
        return self._tts

    # ─────────────────────────────────────────
    # Session Management
    # ─────────────────────────────────────────

    def start_session(self, restaurant_id: str) -> ConversationSession:
        """
        Initialize a new conversation session.
        Loads restaurant context and injects system prompt as first message.
        """
        # Load restaurant context (cached after first load)
        ctx = restaurant_loader.load(restaurant_id)

        # Create session
        session = session_manager.create_session(restaurant_id)

        # Inject system prompt as first message
        session_manager.add_message(
            session_id=session.session_id,
            role="system",
            content=ctx.system_prompt
        )

        logger.info(f"Pipeline session started: {session.session_id} | {restaurant_id}")
        return session

    def get_greeting(self, restaurant_id: str) -> str:
        """Return the restaurant agent's greeting message."""
        ctx = restaurant_loader.load(restaurant_id)
        return ctx.profile["agent_persona"]["greeting"]

    # ─────────────────────────────────────────
    # Order Extraction
    # ─────────────────────────────────────────

    def _extract_order_json(self, text: str) -> Optional[dict]:
        """
        Extract finalized order JSON from LLM response if present.
        Looks for ```json ... ``` block with order_finalized: true.
        """
        pattern = r"```json\s*(.*?)\s*```"
        matches = re.findall(pattern, text, re.DOTALL)

        for match in matches:
            try:
                data = json.loads(match)
                if data.get("order_finalized") is True:
                    return data
            except json.JSONDecodeError:
                continue

        return None

    def _clean_response_text(self, text: str) -> str:
        """
        Remove JSON blocks from LLM response before sending to TTS.
        Customer hears the spoken confirmation, not raw JSON.
        """
        cleaned = re.sub(r"```json.*?```", "", text, flags=re.DOTALL)
        return cleaned.strip()

    # ─────────────────────────────────────────
    # Core Pipeline — Upload Mode
    # ─────────────────────────────────────────

    async def process_audio_turn(
        self,
        session_id: str,
        audio_bytes: bytes,
        language: Optional[str] = None,
    ) -> dict:
        """
        Full pipeline turn: audio in -> text out + audio out.

        Returns:
            dict with transcription, llm response, order if finalized,
            and audio response bytes
        """
        session = session_manager.get_session(session_id)
        if session is None:
            raise ValueError(f"Session not found or expired: {session_id}")

        if session.order_finalized:
            raise ValueError("Order already finalized for this session")

        # ── Stage 1: Speech to Text ──
        logger.info(f"[{session_id}] STT start")
        transcription = await self.stt.transcribe(
            audio_bytes=audio_bytes,
            sample_rate=settings.audio_sample_rate,
            language=language,
        )
        logger.info(f"[{session_id}] STT result: '{transcription.text}'")

        if not transcription.text.strip():
            raise ValueError("Could not transcribe audio — empty result")

        # ── Stage 2: Add user message to history ──
        session_manager.add_message(
            session_id=session_id,
            role="user",
            content=transcription.text
        )

        # ── Stage 3: LLM reasoning ──
        logger.info(f"[{session_id}] LLM start")
        messages = session_manager.get_messages_for_llm(session_id)
        llm_result = await self.llm.chat(messages=messages)
        logger.info(f"[{session_id}] LLM response: '{llm_result.text[:100]}...'")

        # ── Stage 4: Add assistant response to history ──
        session_manager.add_message(
            session_id=session_id,
            role="assistant",
            content=llm_result.text
        )

        # ── Stage 5: Check for finalized order ──
        order = self._extract_order_json(llm_result.text)
        if order:
            session_manager.finalize_order(session_id, order)
            logger.info(f"[{session_id}] Order finalized: {json.dumps(order, indent=2)}")

        # ── Stage 6: Text to Speech ──
        spoken_text = self._clean_response_text(llm_result.text)
        logger.info(f"[{session_id}] TTS start for: '{spoken_text[:80]}...'")
        tts_result = await self.tts.synthesize(text=spoken_text)
        logger.info(f"[{session_id}] TTS done: {len(tts_result.audio_bytes)} bytes")

        return {
            "session_id": session_id,
            "transcription": transcription.text,
            "response_text": spoken_text,
            "response_audio": tts_result.audio_bytes,
            "audio_format": tts_result.format,
            "sample_rate": tts_result.sample_rate,
            "order_finalized": session.order_finalized,
            "final_order": session.final_order,
            "token_usage": {
                "input_tokens": llm_result.input_tokens,
                "output_tokens": llm_result.output_tokens,
                "model": llm_result.model_used,
            }
        }

    # ─────────────────────────────────────────
    # Text-only turn (for testing without audio)
    # ─────────────────────────────────────────

    async def process_text_turn(
        self,
        session_id: str,
        user_text: str,
    ) -> dict:
        """
        Text-only pipeline: skip STT, go straight to LLM -> TTS.
        Useful for testing and for streaming mode later.
        """
        session = session_manager.get_session(session_id)
        if session is None:
            raise ValueError(f"Session not found or expired: {session_id}")

        if session.order_finalized:
            raise ValueError("Order already finalized for this session")

        # ── LLM ──
        session_manager.add_message(session_id=session_id, role="user", content=user_text)
        messages = session_manager.get_messages_for_llm(session_id)
        llm_result = await self.llm.chat(messages=messages)
        session_manager.add_message(session_id=session_id, role="assistant", content=llm_result.text)

        # ── Order check ──
        order = self._extract_order_json(llm_result.text)
        if order:
            session_manager.finalize_order(session_id, order)

        # ── TTS ──
        spoken_text = self._clean_response_text(llm_result.text)
        tts_result = await self.tts.synthesize(text=spoken_text)

        return {
            "session_id": session_id,
            "user_text": user_text,
            "response_text": spoken_text,
            "response_audio": tts_result.audio_bytes,
            "audio_format": tts_result.format,
            "sample_rate": tts_result.sample_rate,
            "order_finalized": session.order_finalized,
            "final_order": session.final_order,
            "token_usage": {
                "input_tokens": llm_result.input_tokens,
                "output_tokens": llm_result.output_tokens,
                "model": llm_result.model_used,
            }
        }

    # ─────────────────────────────────────────
    # Health Check
    # ─────────────────────────────────────────

    async def health_check(self) -> dict:
        """Check all three providers are reachable."""
        return {
            "stt": await self.stt.health_check(),
            "llm": await self.llm.health_check(),
            "tts": await self.tts.health_check(),
        }


# Singleton
orchestrator = PipelineOrchestrator()