import uuid
import logging
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Optional

from providers.base import LLMMessage
from config.settings import settings

logger = logging.getLogger(__name__)


@dataclass
class OrderItem:
    item_id: str
    name: str
    quantity: int
    unit_price: float
    subtotal: float
    special_requests: str = ""


@dataclass
class ConversationSession:
    session_id: str
    restaurant_id: str
    created_at: datetime
    last_active: datetime
    history: list[LLMMessage] = field(default_factory=list)
    order_finalized: bool = False
    final_order: Optional[dict] = None
    customer_name: Optional[str] = None
    order_type: Optional[str] = None        # "delivery" | "pickup"


class SessionManager:
    """
    In-memory session store.
    Manages conversation history with sliding window to control token cost.
    Designed to be swappable with Redis for multi-instance deployment.
    """

    def __init__(self):
        self._sessions: dict[str, ConversationSession] = {}
        self._max_history_turns = settings.max_history_turns
        self._ttl = timedelta(seconds=settings.session_ttl_seconds)

    def create_session(self, restaurant_id: str) -> ConversationSession:
        """Create a new conversation session for a restaurant."""
        session_id = str(uuid.uuid4())
        now = datetime.utcnow()

        session = ConversationSession(
            session_id=session_id,
            restaurant_id=restaurant_id,
            created_at=now,
            last_active=now,
        )

        self._sessions[session_id] = session
        logger.info(f"Session created: {session_id} | restaurant: {restaurant_id}")
        return session

    def get_session(self, session_id: str) -> Optional[ConversationSession]:
        """Retrieve session by ID. Returns None if not found or expired."""
        session = self._sessions.get(session_id)
        if session is None:
            return None

        # Check TTL
        if datetime.utcnow() - session.last_active > self._ttl:
            logger.info(f"Session expired: {session_id}")
            self.delete_session(session_id)
            return None

        return session

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str
    ) -> Optional[ConversationSession]:
        """
        Add a message to session history.
        Applies sliding window — oldest turns are dropped to control token cost.
        System message is always preserved at index 0.
        """
        session = self.get_session(session_id)
        if session is None:
            return None

        session.history.append(LLMMessage(role=role, content=content))
        session.last_active = datetime.utcnow()

        # Sliding window — keep system prompt + last N turns
        # Each "turn" = 1 user message + 1 assistant message = 2 messages
        max_messages = 1 + (self._max_history_turns * 2)  # 1 system + N turns

        if len(session.history) > max_messages:
            # Always keep system prompt (index 0), trim oldest turns after it
            system_msg = session.history[0]
            trimmed = session.history[-(self._max_history_turns * 2):]
            session.history = [system_msg] + trimmed
            logger.debug(f"History trimmed for session: {session_id}")

        return session

    def get_messages_for_llm(self, session_id: str) -> list[LLMMessage]:
        """Return full message history ready to send to LLM."""
        session = self.get_session(session_id)
        if session is None:
            return []
        return session.history.copy()

    def finalize_order(self, session_id: str, order: dict) -> bool:
        """Mark session order as finalized and store the order JSON."""
        session = self.get_session(session_id)
        if session is None:
            return False
        session.order_finalized = True
        session.final_order = order
        session.last_active = datetime.utcnow()
        logger.info(f"Order finalized for session: {session_id}")
        return True

    def delete_session(self, session_id: str):
        """Remove session from store."""
        self._sessions.pop(session_id, None)
        logger.info(f"Session deleted: {session_id}")

    def cleanup_expired(self):
        """Remove all expired sessions. Call periodically."""
        now = datetime.utcnow()
        expired = [
            sid for sid, s in self._sessions.items()
            if now - s.last_active > self._ttl
        ]
        for sid in expired:
            self.delete_session(sid)
        if expired:
            logger.info(f"Cleaned up {len(expired)} expired sessions")

    @property
    def active_session_count(self) -> int:
        return len(self._sessions)


# Singleton
session_manager = SessionManager()