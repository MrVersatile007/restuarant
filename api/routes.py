import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from fastapi.responses import Response
from pydantic import BaseModel

from pipeline.orchestrator import orchestrator
from pipeline.session import session_manager

logger = logging.getLogger(__name__)

router = APIRouter()


# ─────────────────────────────────────────
# Request / Response Models
# ─────────────────────────────────────────

class StartSessionRequest(BaseModel):
    restaurant_id: str


class StartSessionResponse(BaseModel):
    session_id: str
    restaurant_id: str
    greeting: str


class TextTurnRequest(BaseModel):
    session_id: str
    user_text: str


class TextTurnResponse(BaseModel):
    session_id: str
    user_text: str
    response_text: str
    order_finalized: bool
    final_order: Optional[dict] = None
    token_usage: dict


class SessionStatusResponse(BaseModel):
    session_id: str
    restaurant_id: str
    order_finalized: bool
    final_order: Optional[dict] = None
    history_length: int
    active_sessions: int


# ─────────────────────────────────────────
# Routes
# ─────────────────────────────────────────

@router.post("/session/start", response_model=StartSessionResponse)
async def start_session(request: StartSessionRequest):
    """
    Start a new conversation session for a restaurant.
    Returns session_id to use in all subsequent calls.
    """
    try:
        session = orchestrator.start_session(request.restaurant_id)
        greeting = orchestrator.get_greeting(request.restaurant_id)
        return StartSessionResponse(
            session_id=session.session_id,
            restaurant_id=request.restaurant_id,
            greeting=greeting,
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Failed to start session: {e}")
        raise HTTPException(status_code=500, detail="Failed to start session")


@router.post("/conversation/audio")
async def audio_turn(
    session_id: str = Form(...),
    language: Optional[str] = Form(None),
    audio: UploadFile = File(...),
):
    """
    Full pipeline turn with audio input.
    Upload a WAV/MP3 file, get back:
    - transcription text
    - agent response text
    - agent response audio (WAV)
    - order JSON if finalized
    """
    try:
        audio_bytes = await audio.read()

        if not audio_bytes:
            raise HTTPException(status_code=400, detail="Empty audio file")

        result = await orchestrator.process_audio_turn(
            session_id=session_id,
            audio_bytes=audio_bytes,
            language=language,
        )

        # Return audio as binary, metadata in headers
        headers = {
            "X-Session-Id": result["session_id"],
            "X-Transcription": result["transcription"],
            "X-Response-Text": result["response_text"][:200],  # header size limit
            "X-Order-Finalized": str(result["order_finalized"]).lower(),
            "X-Input-Tokens": str(result["token_usage"]["input_tokens"] or 0),
            "X-Output-Tokens": str(result["token_usage"]["output_tokens"] or 0),
        }

        if result["order_finalized"] and result["final_order"]:
            import json
            headers["X-Final-Order"] = json.dumps(result["final_order"])

        media_type = (
            "audio/mpeg" if result["audio_format"] == "mp3" else "audio/wav"
        )

        return Response(
            content=result["response_audio"],
            media_type=media_type,
            headers=headers,
        )

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Audio turn failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Pipeline error")


@router.post("/conversation/text", response_model=TextTurnResponse)
async def text_turn(request: TextTurnRequest):
    """
    Text-only pipeline turn — skips STT, goes straight to LLM -> TTS.
    Best for testing the LLM + order flow without audio.
    """
    try:
        result = await orchestrator.process_text_turn(
            session_id=request.session_id,
            user_text=request.user_text,
        )
        return TextTurnResponse(
            session_id=result["session_id"],
            user_text=result["user_text"],
            response_text=result["response_text"],
            order_finalized=result["order_finalized"],
            final_order=result["final_order"],
            token_usage=result["token_usage"],
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Text turn failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Pipeline error")


@router.get("/session/{session_id}/status", response_model=SessionStatusResponse)
async def session_status(session_id: str):
    """Get current session status, order state and history length."""
    session = session_manager.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found or expired")

    return SessionStatusResponse(
        session_id=session.session_id,
        restaurant_id=session.restaurant_id,
        order_finalized=session.order_finalized,
        final_order=session.final_order,
        history_length=len(session.history),
        active_sessions=session_manager.active_session_count,
    )


@router.get("/session/{session_id}/order")
async def get_order(session_id: str):
    """Get the finalized order JSON for a session."""
    session = session_manager.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found or expired")
    if not session.order_finalized:
        raise HTTPException(status_code=400, detail="Order not finalized yet")
    return {"session_id": session_id, "order": session.final_order}


@router.delete("/session/{session_id}")
async def end_session(session_id: str):
    """End and clean up a session."""
    session = session_manager.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found or expired")
    session_manager.delete_session(session_id)
    return {"message": "Session ended", "session_id": session_id}


@router.get("/health")
async def health_check():
    """Check health of all three pipeline providers."""
    health = await orchestrator.health_check()
    all_healthy = all(health.values())
    return {
        "status": "healthy" if all_healthy else "degraded",
        "providers": health,
        "active_sessions": session_manager.active_session_count,
    }


@router.get("/restaurants")
async def list_restaurants():
    """List all available restaurant profiles."""
    import os
    from config.settings import settings
    profiles_dir = settings.restaurant_profiles_dir
    if not os.path.exists(profiles_dir):
        return {"restaurants": []}
    restaurants = [
        d for d in os.listdir(profiles_dir)
        if os.path.isdir(os.path.join(profiles_dir, d))
    ]
    return {"restaurants": restaurants}