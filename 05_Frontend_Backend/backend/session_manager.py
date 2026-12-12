"""In-memory session state management."""

from __future__ import annotations

import threading
import uuid
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any


class SessionManager:
    def __init__(self) -> None:
        self._sessions: dict[str, dict[str, Any]] = {}
        self._lock = threading.RLock()

    @staticmethod
    def _utc_now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def create(self) -> dict[str, Any]:
        session_id = uuid.uuid4().hex
        session = {
            "session_id": session_id,
            "selected_garment_id": None,
            "camera_index": 0,
            "display_mode": "split",
            "created_at": self._utc_now(),
            "updated_at": self._utc_now(),
        }
        with self._lock:
            self._sessions[session_id] = session
        return deepcopy(session)

    def get(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            session = self._sessions.get(session_id)
            return deepcopy(session) if session else None

    def update(self, session_id: str, **changes: Any) -> dict[str, Any] | None:
        allowed = {"selected_garment_id", "camera_index", "display_mode"}
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return None
            for key, value in changes.items():
                if key in allowed:
                    session[key] = value
            session["updated_at"] = self._utc_now()
            return deepcopy(session)

    def delete(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def clear(self) -> None:
        with self._lock:
            self._sessions.clear()