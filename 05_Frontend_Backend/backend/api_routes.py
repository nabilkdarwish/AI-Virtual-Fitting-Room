"""FastAPI REST, MJPEG stream, and WebSocket routes (`api_routes.py`)."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from typing import Any

from fastapi import APIRouter, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

try:
    from .stream_service import LiveMirrorService
    from .websocket_manager import WebSocketManager
except ImportError:
    from stream_service import LiveMirrorService
    from websocket_manager import WebSocketManager


class StartRequest(BaseModel):
    source_mode: str = Field(default="webcam", description="webcam | adult_photo | kids_photo | uploaded")


class SelectGarmentRequest(BaseModel):
    product_id: str | None = None
    slot: str | None = None  # optional: "top" | "bottom"
    top_id: str | None = None
    bottom_id: str | None = None
    clear_slot: str | None = None  # "top" | "bottom" | "all"


class ViewConfigRequest(BaseModel):
    view_mode: str | None = None  # "mirror" | "split" | "side_by_side"
    split_ratio: float | None = None
    render_mode: str | None = None  # "ai" | "fast"
    fullscreen_mirror: bool | None = None
    filter_category: str | None = None
    filter_clothing_type: str | None = None
    filter_color: str | None = None
    filter_hd_only: bool | None = None


class VoiceCommandRequest(BaseModel):
    transcript: str = Field(..., min_length=1, max_length=300)


def create_api_router(service: LiveMirrorService, ws_manager: WebSocketManager) -> APIRouter:
    """Build all REST, MJPEG streaming, and WebSocket endpoints bound to `service`."""
    router = APIRouter()

    @router.get("/api/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "service": "ai-virtual-fitting-room", "clients": ws_manager.client_count}

    @router.get("/api/status")
    async def get_status() -> dict[str, Any]:
        return service.sessions.snapshot()

    # ---- Catalog Endpoints ----

    @router.get("/api/catalog")
    async def get_catalog(
        category: str | None = Query(default=None),
        clothing_type: str | None = Query(default=None),
        color: str | None = Query(default=None),
        search: str | None = Query(default=None),
        hd_only: bool = Query(default=True),
        limit: int = Query(default=60, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        return service.get_catalog_items(
            category=category,
            clothing_type=clothing_type,
            color=color,
            search=search,
            hd_only=hd_only,
            limit=limit,
            offset=offset,
        )

    @router.get("/api/catalog/filters")
    async def get_catalog_filters(hd_only: bool = Query(default=False)) -> dict[str, Any]:
        return service.get_catalog_filters(hd_only=hd_only)

    @router.get("/api/catalog/image/{product_id}")
    async def get_catalog_image(product_id: str) -> FileResponse:
        img_path = service.resolve_garment_image(product_id)
        if img_path is None:
            raise HTTPException(status_code=404, detail=f"Garment image not found: {product_id}")
        return FileResponse(
            str(img_path),
            headers={"Cache-Control": "public, max-age=3600"},
        )

    # ---- Session & Mirror Control Endpoints ----

    @router.post("/api/session/start")
    async def start_session(req: StartRequest) -> dict[str, Any]:
        try:
            state = service.start_mirror(source_mode=req.source_mode)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        await ws_manager.broadcast("state", state)
        return state

    @router.post("/api/session/stop")
    async def stop_session() -> dict[str, Any]:
        state = service.stop_mirror()
        await ws_manager.broadcast("state", state)
        return state

    @router.post("/api/session/select")
    async def select_garment(req: SelectGarmentRequest) -> dict[str, Any]:
        try:
            state = service.select_garment(
                product_id=req.product_id,
                slot=req.slot,
                top_id=req.top_id,
                bottom_id=req.bottom_id,
                clear_slot=req.clear_slot,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Unknown garment ID: {exc}") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        await ws_manager.broadcast("state", state)
        return state

    @router.post("/api/session/next")
    async def next_garment() -> dict[str, Any]:
        state = service.step_garment(+1)
        await ws_manager.broadcast("state", state)
        return state

    @router.post("/api/session/prev")
    async def prev_garment() -> dict[str, Any]:
        state = service.step_garment(-1)
        await ws_manager.broadcast("state", state)
        return state

    @router.post("/api/session/view")
    async def update_view(req: ViewConfigRequest) -> dict[str, Any]:
        updates = {k: v for k, v in req.model_dump().items() if v is not None}
        try:
            state = service.update_view(**updates)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        await ws_manager.broadcast("state", state)
        return state

    @router.post("/api/session/reset")
    async def reset_session() -> dict[str, Any]:
        state = service.select_garment(clear_slot="all")
        await ws_manager.broadcast("state", state)
        return state

    # ---- Photo Upload & Lookbook Snapshots ----

    @router.post("/api/tryon/upload")
    async def upload_photo(file: UploadFile = File(...)) -> dict[str, Any]:
        raw = await file.read()
        max_bytes = service.config.max_upload_bytes
        if not raw or len(raw) > max_bytes:
            raise HTTPException(
                status_code=400,
                detail=f"Please upload a valid image under {max_bytes // (1024 * 1024)} MB.",
            )
        try:
            state = service.set_uploaded_photo(raw)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        await ws_manager.broadcast("state", state)
        return state

    @router.post("/api/session/snapshot")
    async def save_snapshot() -> dict[str, Any]:
        try:
            snap = await asyncio.to_thread(service.capture_snapshot)
        except (ValueError, OSError, RuntimeError) as exc:
            raise HTTPException(status_code=500, detail=f"Snapshot failed: {exc}") from exc
        await ws_manager.broadcast("snapshot", snap)
        return snap

    @router.get("/api/snapshots")
    async def list_snapshots(limit: int = Query(default=20, ge=1, le=50)) -> dict[str, Any]:
        return {"snapshots": service.display.list_snapshots(limit=limit)}

    @router.get("/api/snapshots/{filename}")
    async def get_snapshot(filename: str) -> FileResponse:
        path = service.display.resolve_snapshot_path(filename)
        if path is None:
            raise HTTPException(status_code=404, detail="Snapshot not found.")
        return FileResponse(str(path))

    # ---- Voice Control ----

    @router.get("/api/voice/commands")
    async def list_voice_commands() -> dict[str, Any]:
        return {"commands": service.voice.supported_commands()}

    @router.post("/api/voice/command")
    async def voice_command(req: VoiceCommandRequest) -> dict[str, Any]:
        result = await asyncio.to_thread(service.execute_voice_command, req.transcript)
        await ws_manager.broadcast("voice", result)
        return result

    # ---- Video Stream (MJPEG) & Single Frame ----

    @router.get("/api/stream/video")
    async def stream_video() -> StreamingResponse:
        return StreamingResponse(
            service.mjpeg_stream(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
            },
        )

    @router.get("/api/stream/frame")
    async def get_single_frame() -> Response:
        try:
            jpg = await asyncio.to_thread(service.get_latest_jpeg)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return Response(
            content=jpg,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    # ---- Real-Time WebSocket (Control Events + Live Telemetry) ----

    @router.websocket("/ws/session")
    async def ws_session(ws: WebSocket) -> None:
        if not await ws_manager.connect(ws):
            return
        push_task: asyncio.Task[None] | None = None
        try:
            if not await ws_manager.send(ws, "state", service.sessions.snapshot()):
                return

            async def _telemetry_pusher() -> None:
                while True:
                    await asyncio.sleep(0.5)
                    if not await ws_manager.send(ws, "telemetry", service.sessions.snapshot()):
                        break

            push_task = asyncio.create_task(_telemetry_pusher())
            while True:
                msg = await ws.receive_json()
                if not isinstance(msg, dict):
                    continue
                action = str(msg.get("type", "")).strip().lower()
                if action == "voice" and msg.get("transcript"):
                    res = await asyncio.to_thread(service.execute_voice_command, str(msg["transcript"]))
                    await ws_manager.broadcast("voice", res)
                elif action == "split" and "split_ratio" in msg:
                    try:
                        state = service.update_view(split_ratio=msg["split_ratio"])
                        await ws_manager.broadcast("state", state)
                    except ValueError as exc:
                        await ws_manager.send(ws, "error", {"detail": str(exc)})
                elif action == "ping":
                    await ws_manager.send(ws, "pong", {})
        except WebSocketDisconnect:
            pass
        finally:
            if push_task is not None:
                push_task.cancel()
                with suppress(asyncio.CancelledError):
                    await push_task
            await ws_manager.disconnect(ws)

    return router
