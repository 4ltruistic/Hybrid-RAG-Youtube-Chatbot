"""Thread-safe conversation memory store built with LangChain message objects."""

from __future__ import annotations

import threading

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage


class SessionMemoryStore:
    """In-memory per-session chat history with a sliding message window."""

    def __init__(self, max_messages: int = 12) -> None:
        self._lock = threading.RLock()
        self._max_messages = max(2, max_messages)
        self._sessions: dict[str, list[BaseMessage]] = {}

    def get_history(self, session_id: str) -> list[BaseMessage]:
        """Return a snapshot copy of messages for a session."""
        with self._lock:
            history = self._sessions.get(session_id)
            if not history:
                return []
            return list(history)

    def append_turn(self, session_id: str, question: str, answer: str) -> None:
        """Append a human/AI turn and trim to the configured window size."""
        with self._lock:
            history = self._sessions.setdefault(session_id, [])
            history.append(HumanMessage(content=question))
            history.append(AIMessage(content=answer))
            if len(history) > self._max_messages:
                self._sessions[session_id] = history[-self._max_messages :]

    def clear_session(self, session_id: str) -> bool:
        """Delete a session's history. Returns True if a session existed."""
        with self._lock:
            return self._sessions.pop(session_id, None) is not None
