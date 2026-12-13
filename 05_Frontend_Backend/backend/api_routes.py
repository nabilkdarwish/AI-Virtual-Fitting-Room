"""FastAPI REST, MJPEG stream, Recommendation, and WebSocket routes (`api_routes.py`)."""

from __future__ import annotations

import asyncio
import base64
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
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
    view_mode: str | None = None  # "mirror" | "split" | "side_by_side" | "hologram"
    split_ratio: float | None = None
    render_mode: str | None = None  # "ai" | "fast"
    fullscreen_mirror: bool | None = None
    filter_category: str | None = None
    filter_clothing_type: str | None = None
    filter_color: str | None = None
    filter_hd_only: bool | None = None


class VoiceCommandRequest(BaseModel):
    transcript: str = Field(..., min_length=1, max_length=300)


class ApplyRecommendationRequest(BaseModel):
    top_id: str | None = None
    bottom_id: str | None = None
    category: str | None = None
    occasion: str = "all"
    hd_only: bool = True


def create_api_router(service: LiveMirrorService, ws_manager: WebSocketManager) -> APIRouter:
    """Build all REST, MJPEG streaming, Recommendation, and WebSocket endpoints bound to `service`."""
    router = APIRouter()
    max_upload_bytes = int(service.config.max_upload_mb) * 1024 * 1024

    @router.get("/api/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "service": "ai-virtual-fitting-room", "clients": ws_manager.client_count}

    @router.get("/api/status")
    async def get_status() -> dict[str, Any]:
        return service.sessions.snapshot()

    @router.get("/api/system/info")
    async def get_system_info() -> dict[str, Any]:
        return await asyncio.to_thread(service.get_system_info)

    @router.get("/api/display/presets")
    async def get_display_presets() -> dict[str, Any]:
        return {"presets": service.display.get_display_presets()}

    # ---- Catalog & Custom Garments ----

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
        return await asyncio.to_thread(
            service.get_catalog_items,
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
        return await asyncio.to_thread(service.get_catalog_filters, hd_only=hd_only)

    @router.get("/api/catalog/custom")
    async def list_custom_garments() -> dict[str, Any]:
        return {"items": service.list_custom_garments()}

    @router.get("/api/catalog/image/{product_id}")
    async def get_catalog_image(product_id: str) -> FileResponse:
        img_path = await asyncio.to_thread(service.resolve_garment_image, product_id)
        if img_path is None:
            raise HTTPException(status_code=404, detail=f"Garment image not found: {product_id}")
        return FileResponse(
            str(img_path),
            headers={"Cache-Control": "public, max-age=3600"},
        )

    # ---- Personalized Fashion Recommendations ----

    @router.get("/api/recommendations")
    async def get_recommendations(
        top_id: str | None = Query(default=None),
        bottom_id: str | None = Query(default=None),
        category: str | None = Query(default=None),
        occasion: str = Query(default="all"),
        hd_only: bool = Query(default=True),
        limit: int = Query(default=6, ge=1, le=20),
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            service.get_recommendations,
            top_id=top_id,
            bottom_id=bottom_id,
            category=category,
            occasion=occasion,
            hd_only=hd_only,
            limit=limit,
        )

    @router.get("/api/recommendations/outfits")
    async def get_outfit_recommendations(
        category: str | None = Query(default=None),
        occasion: str = Query(default="all"),
        color: str | None = Query(default=None),
        hd_only: bool = Query(default=True),
        limit: int = Query(default=5, ge=1, le=12),
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            service.get_outfit_recommendations,
            category=category,
            occasion=occasion,
            color=color,
            hd_only=hd_only,
            limit=limit,
        )

    @router.get("/api/recommendations/similar/{product_id}")
    async def get_similar_garments(
        product_id: str,
        hd_only: bool = Query(default=False),
        limit: int = Query(default=6, ge=1, le=20),
    ) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(
                service.get_similar_garments,
                product_id,
                hd_only=hd_only,
                limit=limit,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Unknown garment ID: {exc}") from exc

    @router.post("/api/recommendations/apply")
    async def apply_recommended_outfit(req: ApplyRecommendationRequest) -> dict[str, Any]:
        try:
            res = await asyncio.to_thread(
                service.apply_recommended_outfit,
                top_id=req.top_id,
                bottom_id=req.bottom_id,
                category=req.category,
                occasion=req.occasion,
                hd_only=req.hd_only,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Unknown garment ID: {exc}") from exc
        await ws_manager.broadcast("state", res["state"])
        return res

    # ---- Session & Mirror Control Endpoints ----

    @router.post("/api/session/start")
    async def start_session(req: StartRequest) -> dict[str, Any]:
        try:
            state = await asyncio.to_thread(service.start_mirror, source_mode=req.source_mode)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        await ws_manager.broadcast("state", state)
        return state

    @router.post("/api/session/stop")
    async def stop_session() -> dict[str, Any]:
        state = await asyncio.to_thread(service.stop_mirror)
        await ws_manager.broadcast("state", state)
        return state

    @router.post("/api/session/select")
    async def select_garment(req: SelectGarmentRequest) -> dict[str, Any]:
        try:
            state = await asyncio.to_thread(
                service.select_garment,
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
        state = await asyncio.to_thread(service.step_garment, 1)
        await ws_manager.broadcast("state", state)
        return state

    @router.post("/api/session/prev")
    async def prev_garment() -> dict[str, Any]:
        state = await asyncio.to_thread(service.step_garment, -1)
        await ws_manager.broadcast("state", state)
        return state

    @router.post("/api/session/view")
    async def update_view(req: ViewConfigRequest) -> dict[str, Any]:
        updates = {k: v for k, v in req.model_dump().items() if v is not None}
        try:
            state = service.sessions.update(**updates)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        service._last_static_render_key = None
        service._wake_event.set()
        await ws_manager.broadcast("state", state)
        return state

    @router.post("/api/session/reset")
    async def reset_session() -> dict[str, Any]:
        state = await asyncio.to_thread(service.select_garment, clear_slot="all")
        await ws_manager.broadcast("state", state)
        return state

    # ---- Photo / Custom Garment Upload & Stateless Render ----

    @router.post("/api/tryon/upload")
    async def upload_photo(file: UploadFile = File(...)) -> dict[str, Any]:
        raw = await file.read()
        if not raw or len(raw) > max_upload_bytes:
            raise HTTPException(status_code=400, detail=f"Please upload a valid image under {service.config.max_upload_mb} MB.")
        try:
            state = await asyncio.to_thread(service.set_uploaded_photo, raw)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        await ws_manager.broadcast("state", state)
        return state

    @router.post("/api/tryon/garment-upload")
    async def upload_custom_garment(
        file: UploadFile = File(...),
        clothing_type: str = Form(default="Tops"),
        name: str | None = Form(default=None),
    ) -> dict[str, Any]:
        raw = await file.read()
        if not raw or len(raw) > max_upload_bytes:
            raise HTTPException(status_code=400, detail=f"Please upload a valid garment image under {service.config.max_upload_mb} MB.")
        try:
            res = await asyncio.to_thread(
                service.set_uploaded_garment,
                raw,
                clothing_type=clothing_type,
                name=name or file.filename,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        await ws_manager.broadcast("state", res["state"])
        return res

    @router.post("/api/tryon/render")
    async def render_single_image(
        person_file: UploadFile = File(...),
        top_id: str | None = Form(default=None),
        bottom_id: str | None = Form(default=None),
        garment_file: UploadFile | None = File(default=None),
        garment_type: str = Form(default="Tops"),
        view_mode: str = Form(default="mirror"),
        render_mode: str = Form(default="ai"),
        split_ratio: float = Form(default=0.5),
        response_format: str = Form(default="jpeg"),
    ) -> Response:
        person_bytes = await person_file.read()
        if not person_bytes or len(person_bytes) > max_upload_bytes:
            raise HTTPException(status_code=400, detail="Invalid or oversized person image.")
        garment_bytes = await garment_file.read() if garment_file is not None else None
        if garment_bytes is not None and len(garment_bytes) > max_upload_bytes:
            raise HTTPException(status_code=400, detail="Oversized garment image.")

        try:
            jpg_bytes, meta = await asyncio.to_thread(
                service.render_image_once,
                person_bytes,
                top_id=top_id,
                bottom_id=bottom_id,
                garment_bytes=garment_bytes,
                garment_type=garment_type,
                view_mode=view_mode,
                render_mode=render_mode,
                split_ratio=split_ratio,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Unknown garment ID: {exc}") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if response_format.strip().lower() == "json":
            import json

            payload = {
                "image_base64": base64.b64encode(jpg_bytes).decode("ascii"),
                "content_type": "image/jpeg",
                "metadata": meta,
            }
            return Response(content=json.dumps(payload), media_type="application/json")

        return Response(
            content=jpg_bytes,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    # ---- Lookbook Snapshots ----

    @router.post("/api/session/snapshot")
    async def save_snapshot() -> dict[str, Any]:
        snap = await asyncio.to_thread(service.capture_snapshot)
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

    @router.delete("/api/snapshots/{filename}")
    async def delete_snapshot(filename: str) -> dict[str, Any]:
        deleted = service.display.delete_snapshot(filename)
        if not deleted:
            raise HTTPException(status_code=404, detail="Snapshot not found.")
        await ws_manager.broadcast("snapshot", {"deleted": filename})
        return {"deleted": filename, "status": "ok"}

    # ---- Voice Control ----

    @router.post("/api/voice/command")
    async def voice_command(req: VoiceCommandRequest) -> dict[str, Any]:
        result = await asyncio.to_thread(service.execute_voice_command, req.transcript)
        await ws_manager.broadcast("voice", result)
        return result

    # ---- Video Stream (MJPEG) & Single Frame ----

    @router.get("/api/stream/video")
    async def stream_video(request: Request) -> StreamingResponse:
        async def _async_mjpeg():
            first_jpg = await asyncio.to_thread(service.get_latest_jpeg)
            last_seq = service.get_frame_seq()
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + first_jpg + b"\r\n"

            idle_cycles = 0
            while not service._stop_flag:
                if await request.is_disconnected():
                    break
                new_seq, jpg = await asyncio.to_thread(service.wait_for_next_jpeg, last_seq, 0.35)
                if service._stop_flag or await request.is_disconnected():
                    break
                if jpg is not None:
                    last_seq = new_seq
                    idle_cycles = 0
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                elif not service.sessions.get_state().mirror_running:
                    idle_cycles += 1
                    if idle_cycles >= 3:
                        break

        return StreamingResponse(
            _async_mjpeg(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
            },
        )

    @router.get("/api/stream/frame")
    async def get_single_frame() -> Response:
        jpg = await asyncio.to_thread(service.get_latest_jpeg)
        return Response(
            content=jpg,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    # ---- Real-Time WebSocket (Control Events + Live Telemetry) ----

    @router.websocket("/ws/session")
    async def ws_session(ws: WebSocket) -> None:
        await ws_manager.connect(ws)
        try:
            await ws.send_json({"type": "state", "payload": service.sessions.snapshot()})

            async def _telemetry_pusher() -> None:
                try:
                    while True:
                        await asyncio.sleep(0.5)
                        await ws.send_json({"type": "telemetry", "payload": service.sessions.snapshot()})
                except Exception:
                    return

            push_task = asyncio.create_task(_telemetry_pusher())
            try:
                while True:
                    msg = await ws.receive_json()
                    action = str(msg.get("type", "")).strip().lower()
                    if action == "voice" and msg.get("transcript"):
                        res = await asyncio.to_thread(service.execute_voice_command, str(msg["transcript"]))
                        await ws_manager.broadcast("voice", res)
                    elif action == "split" and "split_ratio" in msg:
                        state = service.sessions.update(split_ratio=float(msg["split_ratio"]))
                        service._last_static_render_key = None
                        service._wake_event.set()
                        await ws_manager.broadcast("state", state)
                    elif action == "recommend":
                        res = await asyncio.to_thread(
                            service.apply_recommended_outfit,
                            category=msg.get("category"),
                            occasion=str(msg.get("occasion", "all")),
                        )
                        await ws_manager.broadcast("state", res["state"])
                    elif action == "ping":
                        await ws.send_json({"type": "pong", "payload": {}})
            finally:
                push_task.cancel()
        except (WebSocketDisconnect, Exception):
            pass
        finally:
            await ws_manager.disconnect(ws)

    return router
