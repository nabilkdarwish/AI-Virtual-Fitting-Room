"""Async WebSocket connection registry and state broadcaster (`websocket_manager.py`)."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import WebSocket


class WebSocketManager:
    """Manages connected browser clients for real-time telemetry, session sync, and voice events.

    Every connection owns its own send lock so the telemetry pusher, broadcasts and direct
    replies never write to the same socket concurrently. A slow / dead client is dropped
    after `send_timeout_s` instead of blocking every other client.
    """

    def __init__(self, send_timeout_s: float = 2.0, max_clients: int = 32) -> None:
        self._connections: dict[WebSocket, asyncio.Lock] = {}
        self._lock = asyncio.Lock()
        self._send_timeout_s = float(send_timeout_s)
        self._max_clients = int(max_clients)

    async def connect(self, ws: WebSocket) -> bool:
        """Accept a client. Returns False (and closes) if the client limit is reached."""
        await ws.accept()
        async with self._lock:
            if len(self._connections) >= self._max_clients:
                full = True
            else:
                self._connections[ws] = asyncio.Lock()
                full = False
        if full:
            await ws.close(code=1013)  # try again later
            return False
        return True

    async def disconnect(self, ws: WebSocket) -> None:
        async with self._lock:
            self._connections.pop(ws, None)

    async def send(self, ws: WebSocket, event_type: str, payload: dict[str, Any]) -> bool:
        """Send one message to one client. Returns False (and unregisters it) on failure."""
        async with self._lock:
            send_lock = self._connections.get(ws)
        if send_lock is None:
            return False
        try:
            async with send_lock:
                await asyncio.wait_for(
                    ws.send_json({"type": event_type, "payload": payload}),
                    timeout=self._send_timeout_s,
                )
            return True
        except Exception:
            await self.disconnect(ws)
            return False

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        async with self._lock:
            targets = list(self._connections)
        if targets:
            await asyncio.gather(*(self.send(ws, event_type, payload) for ws in targets))

    @property
    def client_count(self) -> int:
        return len(self._connections)
