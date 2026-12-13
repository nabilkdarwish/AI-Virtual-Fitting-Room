"""HTTP and WebSocket API routes for the fitting-room backend."""

from __future__ import annotations

import base64
import binascii
import io
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from PIL import Image, ImageOps

try:
    from .application_config import settings
    from .session_manager import SessionManager
    from .voice_controller import VoiceController
    from .websocket_manager import WebSocketManager
except ImportError:
    from application_config import settings
    from session_manager import SessionManager
    from voice_controller import VoiceController
    from websocket_manager import WebSocketManager


BACKEND_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BACKEND_DIR.parent / "frontend"
PROJECT_ROOT = BACKEND_DIR.parents[1]
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

from services.catalog_service import CatalogRepository


def decode_base64_image(value: str) -> np.ndarray:
    payload = value.strip()
    if "," in payload:
        payload = payload.split(",", 1)[1]
    try:
        raw = base64.b64decode(payload, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"Invalid base64 image payload: {exc}") from exc
    with Image.open(io.BytesIO(raw)) as raw_image:
        image = ImageOps.exif_transpose(raw_image)
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def encode_png(image: np.ndarray) -> str:
    with io.BytesIO() as output:
        Image.fromarray(image).save(output, format="PNG")
        return base64.b64encode(output.getvalue()).decode("ascii")


def encode_jpeg(image: np.ndarray, quality: int = 82) -> str:
    with io.BytesIO() as output:
        Image.fromarray(image).save(output, format="JPEG", quality=quality)
        return base64.b64encode(output.getvalue()).decode("ascii")


def create_router(
    sessions: SessionManager,
    websocket_manager: WebSocketManager,
) -> APIRouter:
    router = APIRouter()
    catalog = CatalogRepository(project_root=PROJECT_ROOT)
    voice = VoiceController()
    tryon_engine = None
    live_processing_lock = threading.Lock()
    tryon_dir = PROJECT_ROOT / "04_Virtual_TryOn"
    if str(tryon_dir) not in sys.path:
        sys.path.insert(0, str(tryon_dir))

    def get_tryon_engine():
        nonlocal tryon_engine
        if tryon_engine is None:
            from tryon_config import TryOnConfig
            from tryon_engine import TryOnEngine

            tryon_engine = TryOnEngine(config=TryOnConfig().validate())
        return tryon_engine


    @router.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "websocket_connections": websocket_manager.connection_count,
            "catalog_items": len(catalog.items),
        }

    @router.get("/api/catalog")
    async def list_catalog(
        department: str = Query("All"),
        clothing_type: str = Query("All"),
        color: str = Query("All colors"),
        query: str = Query("", alias="q"),
        hd_only: bool = Query(False),
    ) -> dict[str, Any]:
        items = catalog.filter_items(
            department=department,
            clothing_type=clothing_type,
            color=color,
            query=query,
            hd_only=hd_only,
        )
        return {
            "count": len(items),
            "departments": catalog.list_departments(),
            "items": items,
        }

    @router.get("/api/catalog/{product_id}")
    async def get_catalog_item(product_id: str) -> dict[str, Any]:
        item = catalog.get_by_id(product_id)
        if item is None:
            raise HTTPException(status_code=404, detail="Catalog item not found")
        image_path = catalog.resolve_image_path(item)
        return {
            **item,
            "image_path": str(image_path.relative_to(PROJECT_ROOT)) if image_path else None,
        }

    @router.post("/api/sessions")
    async def create_session() -> dict[str, Any]:
        session = sessions.create()
        await websocket_manager.broadcast({"type": "session.created", "session": session})
        return session

    @router.get("/api/sessions/{session_id}")
    async def get_session(session_id: str) -> dict[str, Any]:
        session = sessions.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Session not found")
        return session

    @router.patch("/api/sessions/{session_id}")
    async def update_session(session_id: str, changes: dict[str, Any]) -> dict[str, Any]:
        session = sessions.update(session_id, **changes)
        if session is None:
            raise HTTPException(status_code=404, detail="Session not found")
        await websocket_manager.broadcast({"type": "session.updated", "session": session})
        return session

    @router.delete("/api/sessions/{session_id}")
    async def delete_session(session_id: str) -> dict[str, bool]:
        deleted = sessions.delete(session_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Session not found")
        await websocket_manager.broadcast(
            {"type": "session.deleted", "session_id": session_id}
        )
        return {"deleted": True}

    @router.get("/api/tryon/status")
    async def tryon_status() -> dict[str, Any]:
        engine = get_tryon_engine()
        return {
            "status": "ready",
            "modules": engine.get_module_status(),
            "camera": {
                "index": settings.camera_index,
                "width": settings.camera_frame_width,
                "height": settings.camera_frame_height,
                "mirror": settings.camera_mirror_mode,
            },
        }

    @router.post("/api/tryon/photo")
    async def tryon_photo(payload: dict[str, Any]) -> dict[str, Any]:
        person_value = payload.get("person_image")
        garment_value = payload.get("garment_image")
        garment_id = str(payload.get("garment_id") or "")
        session_id = str(payload.get("session_id") or "")

        if not isinstance(person_value, str) or not person_value:
            raise HTTPException(status_code=400, detail="person_image is required")

        garment_source: str | np.ndarray | None = None
        if isinstance(garment_value, str) and garment_value:
            garment_source = decode_base64_image(garment_value)
        elif garment_id:
            item = catalog.get_by_id(garment_id)
            if item is None:
                raise HTTPException(status_code=404, detail="Garment not found")
            resolved = catalog.resolve_image_path(item)
            if resolved is None:
                raise HTTPException(status_code=404, detail="Garment image not found")
            garment_source = str(resolved)

        if session_id:
            session = sessions.get(session_id)
            selected_id = (
                str(session["selected_garment_id"])
                if session and session.get("selected_garment_id")
                else garment_id
            )
            if garment_source is None and selected_id:
                item = catalog.get_by_id(selected_id)
                if item is not None:
                    resolved = catalog.resolve_image_path(item)
                    if resolved is not None:
                        garment_source = str(resolved)

        if garment_source is None:
            raise HTTPException(
                status_code=400,
                detail="garment_image, garment_id, or session garment selection is required",
            )

        try:
            from tryon_config import TryOnConfig

            config = TryOnConfig(
                engine_mode=str(payload.get("engine_mode") or "fast_warp"),
                warping_method=str(payload.get("warping_method") or "tps"),
                blend_mode=str(payload.get("blend_mode") or "feathered"),
                fit_scale_multiplier=float(payload.get("fit_scale_multiplier") or 1.0),
                vertical_offset_ratio=float(payload.get("vertical_offset_ratio") or 0.0),
                enable_lighting_match=bool(payload.get("enable_lighting_match", True)),
                enable_body_shading=bool(payload.get("enable_body_shading", True)),
            ).validate()
            person_rgb = decode_base64_image(person_value)
            result = await run_in_threadpool(
                lambda: get_tryon_engine().process_frame(
                    frame=person_rgb,
                    garment=garment_source,
                    clothing_type=str(payload.get("clothing_type") or "Tops"),
                    is_live_video=False,
                    return_intermediates=False,
                    config=config,
                )
            )
        except (ValueError, TypeError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        await websocket_manager.broadcast(
            {
                "type": "tryon.completed",
                "success": result.success,
                "mode": result.mode_used,
            }
        )
        return {
            "success": result.success,
            "status_message": result.status_message,
            "mode_used": result.mode_used,
            "fps": result.fps,
            "timings_ms": result.timings_ms,
            "output_image": encode_png(result.final_frame),
        }

    @router.post("/api/tryon/live")
    async def tryon_live(payload: dict[str, Any]) -> dict[str, Any]:
        person_value = payload.get("person_image")
        garment_id = str(payload.get("garment_id") or "")
        session_id = str(payload.get("session_id") or "")
        if not isinstance(person_value, str) or not person_value:
            raise HTTPException(status_code=400, detail="person_image is required")

        if not live_processing_lock.acquire(blocking=False):
            raise HTTPException(
                status_code=429,
                detail="A live frame is already being processed",
            )

        try:
            selected_id = garment_id
            if session_id:
                session = sessions.get(session_id)
                if session and session.get("selected_garment_id"):
                    selected_id = str(session["selected_garment_id"])
            if not selected_id:
                raise HTTPException(status_code=400, detail="garment_id is required")

            item = catalog.get_by_id(selected_id)
            if item is None:
                raise HTTPException(status_code=404, detail="Garment not found")
            garment_source = catalog.resolve_image_path(item)
            if garment_source is None:
                raise HTTPException(status_code=404, detail="Garment image not found")

            try:
                from tryon_config import TryOnConfig

                seg_method = payload.get("segmentation_method")
                config = TryOnConfig(
                    engine_mode="fast_warp",
                    warping_method=str(payload.get("warping_method") or "tps"),
                    blend_mode=str(payload.get("blend_mode") or "feathered"),
                    fit_scale_multiplier=float(payload.get("fit_scale_multiplier") or 1.0),
                    vertical_offset_ratio=float(payload.get("vertical_offset_ratio") or 0.0),
                    enable_lighting_match=bool(payload.get("enable_lighting_match", True)),
                    enable_body_shading=bool(payload.get("enable_body_shading", True)),
                    segmentation_method=str(seg_method) if seg_method else None,
                ).validate()
                person_rgb = decode_base64_image(person_value)
                if bool(payload.get("mirror_flip", True)):
                    person_rgb = np.ascontiguousarray(person_rgb[:, ::-1])
                result = await run_in_threadpool(
                    lambda: get_tryon_engine().process_frame(
                        frame=person_rgb,
                        garment=garment_source,
                        clothing_type=str(
                            payload.get("clothing_type") or item.get("clothing_type") or "Tops"
                        ),
                        is_live_video=True,
                        return_intermediates=False,
                        config=config,
                        segmentation_method=config.segmentation_method,
                    )
                )
            except (ValueError, TypeError, OSError) as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
        finally:
            live_processing_lock.release()

        return {
            "success": result.success,
            "status_message": result.status_message,
            "mode_used": result.mode_used,
            "fps": result.fps,
            "timings_ms": result.timings_ms,
            "alignment_status": result.alignment_status,
            "output_image": encode_jpeg(result.final_frame, quality=82),
        }

    @router.patch("/api/display")
    async def update_display(payload: dict[str, str]) -> dict[str, bool | str]:
        try:
            from .display_controller import DisplayController
        except ImportError:
            from display_controller import DisplayController

        mode = payload.get("mode", "split")
        controller = DisplayController(fullscreen=mode in {"fullscreen", "full_mirror"})
        try:
            result = controller.set_mode(mode)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        await websocket_manager.broadcast({"type": "display.updated", "payload": result})
        return result

    @router.post("/api/voice/command")
    async def parse_voice_command(payload: dict[str, str]) -> dict[str, str | None]:
        text = payload.get("text", "")
        result = voice.parse_command(text)
        await websocket_manager.broadcast({"type": "voice.command", "payload": result})
        return result

    @router.post("/api/voice/listen")
    async def listen_voice() -> dict[str, str | None]:
        return await run_in_threadpool(voice.listen_once)

    @router.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        await websocket_manager.connect(websocket)
        try:
            await websocket.send_json({"type": "connected", "status": "ok"})
            while True:
                message = await websocket.receive_json()
                await websocket_manager.broadcast(
                    {"type": "event", "payload": message}
                )
        except WebSocketDisconnect:
            await websocket_manager.disconnect(websocket)
        except Exception:
            await websocket_manager.disconnect(websocket)

    return router
