import asyncio
import base64
import json
import logging
from typing import Optional

from fastapi import WebSocket, WebSocketDisconnect
import wave
import io
from pipeline.vad import VoiceActivityDetector
from pipeline.orchestrator import orchestrator
from pipeline.session import session_manager
from config.settings import settings
from pipeline.vad import VoiceActivityDetector


logger = logging.getLogger(__name__)


class StreamingConversationHandler:
    """
    Handles a single WebSocket conversation session.
    Manages the full streaming loop:
      audio chunks → VAD → buffer → STT → LLM → TTS → audio back
    """

    def __init__(self, websocket: WebSocket, session_id: str):
        self.websocket = websocket
        self.session_id = session_id
        self.vad = VoiceActivityDetector()
        self.audio_buffer = bytearray()
        self.is_processing = False    # prevent overlapping pipeline calls

    # ─────────────────────────────────────────
    # Send helpers
    # ─────────────────────────────────────────

    async def _send(self, message: dict):
        """Send JSON message to client."""
        await self.websocket.send_text(json.dumps(message))

    async def _send_transcript(self, text: str):
        await self._send({"type": "transcript", "text": text})

    async def _send_response_text(self, text: str):
        await self._send({"type": "response_text", "text": text})

    async def _send_response_audio(self, audio_bytes: bytes, fmt: str):
        await self._send({
            "type": "response_audio",
            "audio": base64.b64encode(audio_bytes).decode("utf-8"),
            "format": fmt,
        })

    async def _send_order_finalized(self, order: dict):
        await self._send({"type": "order_finalized", "order": order})

    async def _send_error(self, message: str):
        await self._send({"type": "error", "message": message})

    async def _send_vad_event(self, event: str):
        await self._send({"type": event})

    async def _send_status(self, status: str):
        await self._send({"type": "status", "status": status})

    # ─────────────────────────────────────────
    # Pipeline trigger
    # ─────────────────────────────────────────

    def _pcm_to_wav(self, pcm_bytes: bytes) -> bytes:
        """
        Wrap raw 16-bit PCM bytes in a WAV container.
        Whisper needs a proper WAV file, not raw PCM.
        """
        buffer = io.BytesIO()
        with wave.open(buffer, 'wb') as wav_file:
            wav_file.setnchannels(1)          # mono
            wav_file.setsampwidth(2)          # 16-bit = 2 bytes
            wav_file.setframerate(16000)      # 16kHz
            wav_file.writeframes(pcm_bytes)
        return buffer.getvalue()

    async def _run_pipeline(self, audio_bytes: bytes):
        """
        Run STT → LLM → TTS on buffered audio.
        Called when VAD detects end of speech.
        """
        if self.is_processing:
            logger.warning(f"[{self.session_id}] Pipeline busy, skipping")
            return

        self.is_processing = True

        try:
            await self._send_status("transcribing")

            # ── STT ──
            wav_bytes = self._pcm_to_wav(bytes(audio_bytes))
            transcription = await orchestrator.stt.transcribe(
                audio_bytes=wav_bytes,
                sample_rate=settings.audio_sample_rate,
            )

            if not transcription.text.strip():
                await self._send_error("Could not transcribe audio")
                return

            await self._send_transcript(transcription.text)
            await self._send_status("thinking")

            # ── Add to history ──
            session_manager.add_message(
                session_id=self.session_id,
                role="user",
                content=transcription.text,
            )

            # ── LLM ──
            messages = session_manager.get_messages_for_llm(self.session_id)
            llm_result = await orchestrator.llm.chat(messages=messages)

            session_manager.add_message(
                session_id=self.session_id,
                role="assistant",
                content=llm_result.text,
            )

            # ── Order check ──
            order = orchestrator._extract_order_json(llm_result.text)
            if order:
                session_manager.finalize_order(self.session_id, order)

            spoken_text = orchestrator._clean_response_text(llm_result.text)
            await self._send_response_text(spoken_text)
            await self._send_status("speaking")

            # ── TTS with fallback ──
            try:
                tts_result = await orchestrator.tts.synthesize(text=spoken_text)
            except Exception as e:
                logger.warning(f"Primary TTS failed: {e} — trying fallback")
                from providers.tts.coqui_provider import CoquiTTSProvider
                fallback = CoquiTTSProvider()
                tts_result = await fallback.synthesize(text=spoken_text)
                await self._send_response_audio(tts_result.audio_bytes, tts_result.format)

            # ── Finalized order notification ──
            session = session_manager.get_session(self.session_id)
            if session and session.order_finalized:
                await self._send_order_finalized(session.final_order)

            await self._send_status("listening")

        except Exception as e:
            logger.error(f"[{self.session_id}] Pipeline error: {e}", exc_info=True)
            await self._send_error(f"Pipeline error: {str(e)}")
        finally:
            self.is_processing = False
            self.vad.reset()
            self.audio_buffer = bytearray()

    # ─────────────────────────────────────────
    # Text turn (for testing without audio)
    # ─────────────────────────────────────────

    async def _handle_text_message(self, text: str):
        """Handle text message from client — skip STT, go straight to LLM."""
        if self.is_processing:
            await self._send_error("Still processing previous message")
            return

        self.is_processing = True
        try:
            await self._send_status("thinking")

            session_manager.add_message(
                session_id=self.session_id,
                role="user",
                content=text,
            )

            messages = session_manager.get_messages_for_llm(self.session_id)
            llm_result = await orchestrator.llm.chat(messages=messages)

            session_manager.add_message(
                session_id=self.session_id,
                role="assistant",
                content=llm_result.text,
            )

            order = orchestrator._extract_order_json(llm_result.text)
            if order:
                session_manager.finalize_order(self.session_id, order)

            spoken_text = orchestrator._clean_response_text(llm_result.text)
            await self._send_response_text(spoken_text)
            await self._send_status("speaking")

            tts_result = await orchestrator.tts.synthesize(text=spoken_text)
            await self._send_response_audio(tts_result.audio_bytes, tts_result.format)

            session = session_manager.get_session(self.session_id)
            if session and session.order_finalized:
                await self._send_order_finalized(session.final_order)

            await self._send_status("listening")

        except Exception as e:
            logger.error(f"[{self.session_id}] Text pipeline error: {e}", exc_info=True)
            await self._send_error(str(e))
        finally:
            self.is_processing = False

    # ─────────────────────────────────────────
    # Main loop
    # ─────────────────────────────────────────

    async def run(self):
        """
        Main WebSocket loop.
        Receives binary audio chunks or JSON text messages.
        """
        await self._send_status("listening")
        logger.info(f"[{self.session_id}] Streaming handler started")

        try:
            while True:
                message = await self.websocket.receive()

                # ── Binary: audio chunk ──
                if "bytes" in message and message["bytes"]:
                    chunk = message["bytes"]
                    vad_result = self.vad.process_chunk(chunk)

                    if vad_result["speech_started"]:
                        await self._send_vad_event("vad_speech_start")
                        self.audio_buffer = bytearray()

                    if vad_result["is_speech"]:
                        self.audio_buffer.extend(chunk)

                    if vad_result["speech_ended"] and len(self.audio_buffer) > 0:
                        await self._send_vad_event("vad_speech_end")
                        if len(self.audio_buffer) >= VoiceActivityDetector.MIN_AUDIO_BYTES:
                            # Extra energy check — reject if audio is too quiet
                            import numpy as np
                            audio_array = np.frombuffer(bytes(self.audio_buffer), dtype=np.int16).astype(np.float32)
                            rms = np.sqrt(np.mean(audio_array ** 2))
                            if rms > 50:    # minimum energy threshold
                                asyncio.create_task(
                                    self._run_pipeline(bytes(self.audio_buffer))
                                )
                            else:
                                logger.debug(f"Audio too quiet (rms={rms:.1f}), skipping")
                                self.audio_buffer = bytearray()
                                self.vad.reset()
                        else:
                            logger.debug(f"Buffer too small ({len(self.audio_buffer)} bytes), skipping")
                            self.audio_buffer = bytearray()
                            self.vad.reset()

                # ── Text: JSON message ──
                elif "text" in message and message["text"]:
                    try:
                        data = json.loads(message["text"])
                        msg_type = data.get("type")

                        if msg_type == "text":
                            # Text turn — skip STT
                            await self._handle_text_message(data.get("text", ""))

                        elif msg_type == "ping":
                            await self._send({"type": "pong"})

                        elif msg_type == "end_session":
                            await self._send_status("ended")
                            break

                    except json.JSONDecodeError:
                        await self._send_error("Invalid JSON message")

        except WebSocketDisconnect:
            logger.info(f"[{self.session_id}] Client disconnected")
        except Exception as e:
            logger.error(f"[{self.session_id}] WebSocket error: {e}", exc_info=True)
        finally:
            logger.info(f"[{self.session_id}] Streaming handler ended")