"""Real-time webcam/photo capture and VirtualTryOnEngine streaming service (`stream_service.py`).

Threading model
---------------
* ONE background worker thread owns frame production (webcam read -> engine -> JPEG).
* REST / WebSocket handlers only change session state and wake the worker.
* The camera handle is guarded by `_cam_lock`, so Stop / Start / source switching from the
  API can never release the camera while the worker is in the middle of a read.
* The engine has its own internal lock, so the rare synchronous renders (first frame,
  snapshot before any frame exists) are serialized with the worker safely.
* MJPEG clients are served by an *async* generator that only reads the latest JPEG
  (no thread is blocked per viewer, disconnected viewers are dropped on the next write).
"""

from __future__ import annotations

import asyncio
import importlib
import sys
import threading
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    from .application_config import DEFAULT_APP_CONFIG, AppConfig
    from .display_controller import DisplayController
    from .session_manager import VALID_SOURCES, SessionManager
    from .voice_controller import VoiceCommandController
except ImportError:
    from application_config import DEFAULT_APP_CONFIG, AppConfig
    from display_controller import DisplayController
    from session_manager import VALID_SOURCES, SessionManager
    from voice_controller import VoiceCommandController

_RENDER_FIELDS = frozenset({"view_mode", "split_ratio", "render_mode"})
_FRAME_WARNING_PREFIX = "Frame processing warning"
_STATIC_ERROR_PREFIX = "Static render error"


def _ensure_project_paths(root: Path) -> None:
    for p in (root, root / "01_Computer_Vision", root / "03_AI_Models", root / "04_Virtual_TryOn"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def _default_engine_factory(config: AppConfig) -> Callable[[], Any]:
    def build() -> Any:
        tryon = importlib.import_module("04_Virtual_TryOn")
        cfg = tryon.TryOnConfig(tps_grid_stride=config.tps_grid_stride)
        return tryon.VirtualTryOnEngine(config=cfg, device=config.default_device, mirror_live_input=True)

    return build


def _default_camera_factory(config: AppConfig) -> Callable[[int], Any]:
    def open_camera(index: int) -> Any:
        from camera_manager import CameraManager
        from vision_config import VisionConfig

        cam = CameraManager(
            config=VisionConfig(
                camera_index=index,
                frame_width=config.camera_width,
                frame_height=config.camera_height,
            )
        )
        cam.open()
        return cam

    return open_camera


def _default_adult_image_provider() -> np.ndarray:
    return importlib.import_module("model_evaluation")._find_demo_person_image()


def _mjpeg_chunk(jpg: bytes) -> bytes:
    return (
        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
        + str(len(jpg)).encode()
        + b"\r\n\r\n"
        + jpg
        + b"\r\n"
    )


class LiveMirrorService:
    """Owns VirtualTryOnEngine, laptop webcam lifecycle, static photos, and MJPEG frame production."""

    def __init__(
        self,
        config: AppConfig = DEFAULT_APP_CONFIG,
        session_manager: SessionManager | None = None,
        display_controller: DisplayController | None = None,
        voice_controller: VoiceCommandController | None = None,
        *,
        lazy_engine: bool = False,
        engine_factory: Callable[[], Any] | None = None,
        camera_factory: Callable[[int], Any] | None = None,
        adult_image_provider: Callable[[], np.ndarray] | None = None,
    ) -> None:
        self.config = config
        self.sessions = session_manager or SessionManager(default_top_id=config.default_top_id)
        self.display = display_controller or DisplayController(config=config)
        self.voice = voice_controller or VoiceCommandController()

        _ensure_project_paths(Path(config.project_root))
        self._engine_factory = engine_factory or _default_engine_factory(config)
        self._camera_factory = camera_factory or _default_camera_factory(config)
        self._adult_provider = adult_image_provider or _default_adult_image_provider

        self._engine: Any | None = None
        self._engine_lock = threading.RLock()
        self._select_lock = threading.RLock()
        self._static_lock = threading.Lock()
        self._frame_cond = threading.Condition(threading.RLock())

        self._latest_bgr: np.ndarray | None = None
        self._latest_jpeg: bytes | None = None
        self._frame_seq: int = 0

        # Static studio images (loaded lazily on first need)
        self._adult_bgr: np.ndarray | None = None
        self._kids_bgr: np.ndarray | None = None
        self._uploaded_bgr: np.ndarray | None = None
        self._upload_counter: int = 0

        # Camera + background worker state
        self._cam: Any | None = None
        self._cam_lock = threading.RLock()
        self._wake_event = threading.Event()
        self._stop_event = threading.Event()
        self._last_static_render_key: tuple[Any, ...] | None = None
        self._last_selected_id: str | None = None
        self._closed = False

        if not lazy_engine:
            self._ensure_engine()

        self._thread = threading.Thread(target=self._worker_loop, name="vfr-mirror-worker", daemon=True)
        self._thread.start()

    # ---- Engine ----

    def _ensure_engine(self) -> Any:
        with self._engine_lock:
            if self._engine is None:
                if self._closed:
                    raise RuntimeError("LiveMirrorService is closed.")
                self._engine = self._engine_factory()
            return self._engine

    @property
    def engine(self) -> Any:
        return self._ensure_engine()

    def invalidate_render(self) -> None:
        """Force the worker to re-render the current static photo and wake it up."""
        self._last_static_render_key = None
        self._wake_event.set()

    # ---- Catalog ----

    def _filtered_items(
        self,
        *,
        category: str | None = None,
        clothing_type: str | None = None,
        color: str | None = None,
        search: str | None = None,
        hd_only: bool = True,
    ) -> list[Any]:
        items = list(self.engine.loader.list_items(hd_only=hd_only))
        if category and category.strip().casefold() != "all":
            cat_cf = category.strip().casefold()
            items = [it for it in items if it.target_category.casefold() == cat_cf]
        if clothing_type and clothing_type.strip().casefold() != "all":
            ct_cf = clothing_type.strip().casefold()
            items = [it for it in items if it.clothing_type.casefold() == ct_cf]
        if color and color.strip().casefold() != "all":
            col_cf = color.strip().casefold()
            items = [it for it in items if col_cf in (it.color or "").casefold()]
        if search and search.strip():
            q = search.strip().casefold()[:80]
            items = [
                it
                for it in items
                if q in it.product_name.casefold()
                or q in (it.article_type or "").casefold()
                or q in (it.color or "").casefold()
                or q in it.product_id.casefold()
            ]
        return items

    def get_catalog_items(
        self,
        *,
        category: str | None = None,
        clothing_type: str | None = None,
        color: str | None = None,
        search: str | None = None,
        hd_only: bool = True,
        limit: int = 60,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Query the modesty-filtered catalog with pagination."""
        filtered = self._filtered_items(
            category=category, clothing_type=clothing_type, color=color, search=search, hd_only=hd_only
        )
        limit = max(1, min(200, int(limit)))
        offset = max(0, int(offset))
        page = filtered[offset : offset + limit]
        return {
            "total": len(filtered),
            "offset": offset,
            "limit": limit,
            "items": [
                {
                    "product_id": it.product_id,
                    "product_name": it.product_name,
                    "target_category": it.target_category,
                    "clothing_type": it.clothing_type,
                    "article_type": it.article_type,
                    "color": it.color,
                    "is_hd": bool(it.is_hd),
                    "image_url": f"/api/catalog/image/{it.product_id}",
                }
                for it in page
            ],
        }

    def get_catalog_filters(self, hd_only: bool = False) -> dict[str, Any]:
        """Return category, clothing type, and color counts for filter UI controls."""
        items = self.engine.loader.list_items(hd_only=hd_only)
        cat_counts: dict[str, int] = {}
        type_counts: dict[str, int] = {}
        color_counts: dict[str, int] = {}
        for it in items:
            cat_counts[it.target_category] = cat_counts.get(it.target_category, 0) + 1
            type_counts[it.clothing_type] = type_counts.get(it.clothing_type, 0) + 1
            if it.color and it.color.strip():
                c_norm = it.color.strip()
                color_counts[c_norm] = color_counts.get(c_norm, 0) + 1
        top_colors = sorted(color_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:24]
        return {
            "total_items": len(items),
            "hd_only": hd_only,
            "categories": [
                {"name": c, "count": cat_counts[c]} for c in ("Men", "Women", "Boys", "Girls") if cat_counts.get(c, 0) > 0
            ],
            "clothing_types": [
                {"name": t, "count": type_counts[t]}
                for t in ("Tops", "Bottoms", "Dresses", "Other")
                if type_counts.get(t, 0) > 0
            ],
            "colors": [{"name": k, "count": v} for k, v in top_colors],
        }

    def get_item(self, product_id: str) -> Any:
        """Return a catalog item or raise KeyError."""
        return self.engine.loader.get_item(product_id)

    def resolve_garment_image(self, product_id: str) -> Path | None:
        try:
            item = self.get_item(product_id)
        except KeyError:
            return None
        path = Path(item.image_path)
        return path if path.is_file() else None

    # ---- Static sources ----

    def _get_static_frame(self, source_mode: str) -> np.ndarray:
        with self._static_lock:
            if source_mode == "uploaded" and self._uploaded_bgr is not None:
                return self._uploaded_bgr
            if source_mode == "kids_photo":
                if self._kids_bgr is None and Path(self.config.kids_sample_path).is_file():
                    self._kids_bgr = cv2.imread(str(self.config.kids_sample_path))
                if self._kids_bgr is not None:
                    return self._kids_bgr
            if self._adult_bgr is None:
                self._adult_bgr = self._adult_provider()
            return self._adult_bgr

    # ---- Camera ----

    @property
    def camera_open(self) -> bool:
        with self._cam_lock:
            return self._cam is not None

    def _open_camera_with_fallback(self) -> tuple[bool, str | None]:
        """Try the configured webcam index, then the fallback indices, verifying a real frame."""
        with self._cam_lock:
            if self._cam is not None:
                return True, None
            tried: list[int] = [self.config.camera_index]
            tried += [i for i in self.config.camera_fallback_indices if i not in tried]
            last_err = "No camera device found."
            for idx in tried:
                cam = None
                try:
                    cam = self._camera_factory(idx)
                    ok, frame = cam.read_frame()
                    if ok and frame is not None and getattr(frame, "size", 0) > 0:
                        self._cam = cam
                        return True, None
                    last_err = f"Camera index {idx} opened but returned no frames."
                except Exception as exc:  # noqa: BLE001 - any driver error means "try next index"
                    last_err = str(exc)
                if cam is not None:
                    try:
                        cam.release()
                    except Exception:  # noqa: BLE001
                        pass
            return False, f"Laptop webcam could not be opened ({last_err}). Use Adult/Kids Photo or Upload instead."

    def _release_camera(self) -> None:
        with self._cam_lock:
            cam, self._cam = self._cam, None
            if cam is not None:
                try:
                    cam.release()
                except Exception:  # noqa: BLE001
                    pass

    def _reset_engine_temporal_state(self) -> None:
        with self._engine_lock:
            engine = self._engine
        if engine is not None:
            engine.reset_session()

    # ---- Session control ----

    def start_mirror(self, source_mode: str = "webcam") -> dict[str, Any]:
        """Start the mirror in webcam, adult_photo, kids_photo, or uploaded mode."""
        if source_mode not in VALID_SOURCES:
            raise ValueError(f"Invalid source_mode: {source_mode!r}. Expected one of {sorted(VALID_SOURCES)}.")
        if source_mode == "uploaded" and self._uploaded_bgr is None:
            raise ValueError("No uploaded photo yet. Upload a photo first.")

        if source_mode == "webcam":
            ok, err = self._open_camera_with_fallback()
            if ok:
                self.sessions.update(mirror_running=True, source_mode="webcam", camera_available=True, camera_error=None)
            else:
                # Stay responsive: fall back to the studio photo and explain why.
                self.sessions.update(
                    mirror_running=True, source_mode="adult_photo", camera_available=False, camera_error=err
                )
        else:
            self._release_camera()
            self.sessions.update(mirror_running=True, source_mode=source_mode, camera_error=None)

        self._reset_engine_temporal_state()
        self.invalidate_render()
        return self.sessions.snapshot()

    def stop_mirror(self) -> dict[str, Any]:
        """Stop live capture & release the webcam immediately so CPU/GPU drop to idle."""
        self._release_camera()
        state = self.sessions.update(
            mirror_running=False,
            active_engine_mode="idle",
            live_fps=0.0,
            person_detected=False,
        )
        self.invalidate_render()
        return state

    def update_view(self, **changes: Any) -> dict[str, Any]:
        """Apply client view / filter changes; re-render only if a rendering field changed."""
        before = self.sessions.get_state()
        state = self.sessions.update_client_view(**changes)
        if any(state.get(k) != getattr(before, k) for k in _RENDER_FIELDS if k in changes):
            self.invalidate_render()
        return state

    def select_garment(
        self,
        *,
        product_id: str | None = None,
        slot: str | None = None,
        top_id: str | None = None,
        bottom_id: str | None = None,
        clear_slot: str | None = None,
    ) -> dict[str, Any]:
        """Select a garment into its matching slot (supports simultaneous Top + Bottom outfits).

        Raises KeyError for unknown product IDs and ValueError for invalid slot usage.
        """
        if slot not in (None, "top", "bottom"):
            raise ValueError(f"Invalid slot: {slot!r}. Expected 'top' or 'bottom'.")
        if clear_slot not in (None, "top", "bottom", "all"):
            raise ValueError(f"Invalid clear_slot: {clear_slot!r}. Expected 'top', 'bottom' or 'all'.")

        with self._select_lock:
            cur = self.sessions.get_state()
            new_top, new_bottom = cur.top_id, cur.bottom_id
            selected: str | None = None

            if clear_slot is not None:
                if clear_slot in ("top", "all"):
                    new_top = None
                if clear_slot in ("bottom", "all"):
                    new_bottom = None
            elif product_id is not None:
                item = self.get_item(product_id)
                if item.clothing_type == "Other":
                    raise ValueError(
                        f"{item.product_id} is a set or accessory and cannot be fitted as a single garment yet."
                    )
                is_bottom = item.clothing_type == "Bottoms"
                if slot == "bottom" and not is_bottom:
                    raise ValueError(f"{item.product_id} is {item.clothing_type}; it cannot be worn in the bottom slot.")
                if slot == "top" and is_bottom:
                    raise ValueError(f"{item.product_id} is Bottoms; it cannot be worn in the top slot.")
                if is_bottom:
                    new_bottom = item.product_id
                    if new_top and self._is_dress(new_top):
                        new_top = None  # trousers replace a dress
                else:
                    new_top = item.product_id
                    if item.clothing_type == "Dresses":
                        new_bottom = None  # a dress replaces trousers
                selected = item.product_id
            else:
                if top_id is not None:
                    if top_id == "":
                        new_top = None
                    else:
                        item = self.get_item(top_id)
                        if item.clothing_type not in {"Tops", "Dresses"}:
                            raise ValueError(
                                f"{top_id} is {item.clothing_type}; only Tops or Dresses fit the top slot."
                            )
                        new_top = item.product_id
                        if item.clothing_type == "Dresses":
                            new_bottom = None
                if bottom_id is not None:
                    if bottom_id == "":
                        new_bottom = None
                    else:
                        item = self.get_item(bottom_id)
                        if item.clothing_type != "Bottoms":
                            raise ValueError(f"{bottom_id} is {item.clothing_type}; only Bottoms fit the bottom slot.")
                        new_bottom = item.product_id

            if new_top and new_bottom and self._is_dress(new_top):
                raise ValueError("A Dress is a full-body garment and cannot be combined with Bottoms.")

            if selected is not None:
                self._last_selected_id = selected
            if (new_top, new_bottom) == (cur.top_id, cur.bottom_id):
                return self.sessions.snapshot()

            self._reset_engine_temporal_state()
            state = self.sessions.update(top_id=new_top, bottom_id=new_bottom)
            self.invalidate_render()
            return state

    def _is_dress(self, product_id: str) -> bool:
        try:
            return self.get_item(product_id).clothing_type == "Dresses"
        except KeyError:
            return False

    def step_garment(self, direction: int = 1) -> dict[str, Any]:
        """Step Next (+1) or Previous (-1) through the currently active catalog filter."""
        with self._select_lock:
            st = self.sessions.get_state()
            items = self._filtered_items(
                category=st.filter_category,
                clothing_type=st.filter_clothing_type,
                color=st.filter_color,
                hd_only=st.filter_hd_only,
            )
            if not items:
                return self.sessions.snapshot()
            ids = [it.product_id for it in items]
            step = 1 if direction >= 0 else -1
            ref = self._last_selected_id if self._last_selected_id in ids else None
            if ref is None:
                ref = st.bottom_id if st.filter_clothing_type == "Bottoms" else (st.top_id or st.bottom_id)
            if ref in ids:
                idx = (ids.index(ref) + step) % len(ids)
            else:
                idx = 0 if step > 0 else len(ids) - 1
            return self.select_garment(product_id=ids[idx])

    def apply_filters_and_select(self, **filters: Any) -> tuple[dict[str, Any], bool]:
        """Set catalog filters, then wear the first matching item (unless one is already worn).

        Returns (state, found). Falls back from HD-only to the full catalog when the HD studio
        set has no match. When nothing matches, the filters are kept and the outfit is unchanged.
        """
        with self._select_lock:
            self.sessions.update(**filters)
            st = self.sessions.get_state()
            kwargs = {"category": st.filter_category, "clothing_type": st.filter_clothing_type, "color": st.filter_color}
            items = self._filtered_items(hd_only=st.filter_hd_only, **kwargs)
            if not items and st.filter_hd_only:
                items = self._filtered_items(hd_only=False, **kwargs)
                if items:
                    self.sessions.update(filter_hd_only=False)
            if not items:
                return self.sessions.snapshot(), False
            ids = [it.product_id for it in items]
            worn = st.bottom_id if st.filter_clothing_type == "Bottoms" else st.top_id
            if worn in ids:
                self._last_selected_id = worn
                return self.sessions.snapshot(), True
            return self.select_garment(product_id=ids[0]), True

    def set_uploaded_photo(self, image_bytes: bytes) -> dict[str, Any]:
        """Decode an uploaded user photo and immediately render the active outfit onto it."""
        if not image_bytes:
            raise ValueError("Uploaded file is empty.")
        if len(image_bytes) > self.config.max_upload_bytes:
            raise ValueError(f"Image is larger than {self.config.max_upload_bytes // (1024 * 1024)} MB.")
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            raise ValueError("Uploaded file is not a valid PNG/JPEG image.")
        h, w = bgr.shape[:2]
        if min(h, w) < 64:
            raise ValueError("Image is too small (minimum 64x64 pixels).")
        max_side = int(self.config.max_upload_side_px)
        if max(h, w) > max_side:
            s = max_side / float(max(h, w))
            bgr = cv2.resize(bgr, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
        with self._static_lock:
            self._uploaded_bgr = np.ascontiguousarray(bgr)
            self._upload_counter += 1
        return self.start_mirror(source_mode="uploaded")

    def capture_snapshot(self) -> dict[str, Any]:
        """Save the latest rendered Virtual Mirror frame to snapshots/."""
        with self._frame_cond:
            bgr = None if self._latest_bgr is None else self._latest_bgr.copy()
        if bgr is None:
            bgr = self.render_once_sync().output_bgr
        st = self.sessions.get_state()
        gids = [x for x in (st.top_id, st.bottom_id) if x]
        return self.display.save_snapshot(bgr, garment_ids=gids, view_mode=st.view_mode)

    # ---- Voice ----

    def execute_voice_command(self, transcript: str) -> dict[str, Any]:
        """Parse and execute a spoken English or Arabic command on the live session."""
        act = self.voice.parse_command(transcript)
        message = act.message
        success = act.action not in ("unknown",)
        snapshot_info: dict[str, Any] | None = None
        p = act.params
        try:
            if act.action == "next":
                self.step_garment(+1)
            elif act.action == "prev":
                self.step_garment(-1)
            elif act.action == "start_mirror":
                st = self.start_mirror(source_mode=p.get("source_mode", "webcam"))
                if p.get("source_mode", "webcam") == "webcam" and st.get("source_mode") != "webcam":
                    message = st.get("camera_error") or "Webcam unavailable; showing the studio photo."
                    success = False
            elif act.action == "stop_mirror":
                self.stop_mirror()
            elif act.action == "reset":
                self.select_garment(clear_slot="all")
            elif act.action == "set_view":
                self.sessions.update(view_mode=p["view_mode"], fullscreen_mirror=False)
                self.invalidate_render()
            elif act.action == "toggle_fullscreen":
                self.sessions.update(fullscreen_mirror=bool(p.get("fullscreen", True)))
            elif act.action == "set_render_mode":
                self.sessions.update(render_mode=p["render_mode"])
                self.invalidate_render()
            elif act.action == "show_catalog":
                self.sessions.update(filter_category="All", filter_clothing_type="All", filter_color="All")
            elif act.action in ("set_category", "set_type", "set_color", "set_filters"):
                mapping = {"category": "filter_category", "clothing_type": "filter_clothing_type", "color": "filter_color"}
                filters = {mapping[k]: v for k, v in p.items() if k in mapping}
                _, found = self.apply_filters_and_select(**filters)
                if not found:
                    message = f"No garments match {', '.join(str(v) for v in p.values())} in the catalog."
                    success = False
            elif act.action == "snapshot":
                snapshot_info = self.capture_snapshot()
        except (KeyError, ValueError, OSError, RuntimeError) as exc:
            message = f"Could not run '{act.action}': {exc}"
            success = False

        state = self.sessions.update(last_voice_transcript=act.transcript, last_voice_action=message)
        voice_action = act.to_dict()
        voice_action["message"] = message
        return {"voice_action": voice_action, "state": state, "snapshot": snapshot_info, "success": success}

    # ---- Frame production & MJPEG streaming ----

    def _publish_frame(self, bgr: np.ndarray) -> None:
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(self.config.jpeg_quality)])
        if not ok:
            return
        jpg = buf.tobytes()
        with self._frame_cond:
            self._latest_bgr = bgr
            self._latest_jpeg = jpg
            self._frame_seq += 1
            self._frame_cond.notify_all()

    def _record_telemetry(self, out: Any) -> None:
        self.sessions.update_telemetry(
            person_detected=out.person_detected,
            active_engine_mode=out.active_mode,
            device_used=out.device_used,
            precision_used=out.precision_used,
            live_fps=out.live_fps,
            total_latency_ms=out.total_latency_ms,
            peak_vram_mb=out.peak_vram_mb,
            stage_timings_ms=out.stage_timings_ms,
        )

    def _render(self, frame_bgr: np.ndarray, st: Any, *, live: bool) -> Any:
        return self.engine.process_frame(
            frame_bgr,
            top_id=st.top_id,
            bottom_id=st.bottom_id,
            live_mode=live,
            use_ai=(st.render_mode == "ai"),
            view_mode=st.view_mode,
            split_ratio=st.split_ratio,
        )

    def render_once_sync(self) -> Any:
        """Render one synchronous frame of the current static source (first paint / snapshot)."""
        st = self.sessions.get_state()
        src_mode = "adult_photo" if st.source_mode == "webcam" else st.source_mode
        out = self._render(self._get_static_frame(src_mode), st, live=False)
        self._record_telemetry(out)
        self._publish_frame(out.output_bgr)
        return out

    def get_latest_jpeg(self) -> bytes:
        with self._frame_cond:
            if self._latest_jpeg is not None:
                return self._latest_jpeg
        self.render_once_sync()
        with self._frame_cond:
            if self._latest_jpeg is None:
                raise RuntimeError("Renderer produced no frame.")
            return self._latest_jpeg

    async def mjpeg_stream(self, keepalive_s: float = 2.0, poll_s: float = 0.015) -> AsyncIterator[bytes]:
        """Async MJPEG generator: yields each new frame once; re-sends the last frame as keep-alive."""
        first = await asyncio.to_thread(self.get_latest_jpeg)
        with self._frame_cond:
            last_seq = self._frame_seq
        yield _mjpeg_chunk(first)
        last_sent = time.monotonic()
        while not self._stop_event.is_set():
            with self._frame_cond:
                seq, jpg = self._frame_seq, self._latest_jpeg
            now = time.monotonic()
            if jpg is not None and (seq != last_seq or now - last_sent >= keepalive_s):
                last_seq, last_sent = seq, now
                yield _mjpeg_chunk(jpg)
            else:
                await asyncio.sleep(poll_s)

    # ---- Background worker ----

    def _fallback_to_photo(self, err: str | None) -> None:
        self._release_camera()
        self.sessions.update(source_mode="adult_photo", camera_available=False, camera_error=err)
        self.invalidate_render()

    def _worker_loop(self) -> None:
        min_frame_dt = 1.0 / max(1.0, float(self.config.target_stream_fps))
        read_failures = [0]  # mutable counter shared with _webcam_step
        while not self._stop_event.is_set():
            try:
                st = self.sessions.get_state()
                if not st.mirror_running:
                    self._release_camera()
                    read_failures[0] = 0
                    self._wake_event.wait(timeout=0.25)
                    self._wake_event.clear()
                elif st.source_mode == "webcam":
                    self._webcam_step(st, min_frame_dt, read_failures)
                else:
                    self._static_step(st)
            except Exception as exc:  # noqa: BLE001 - the worker must never die silently
                try:
                    self.sessions.update(camera_error=f"Mirror worker error: {exc}")
                except Exception:  # noqa: BLE001
                    pass
                self._stop_event.wait(0.5)

    def _webcam_step(self, st: Any, min_frame_dt: float, failures: list[int]) -> None:
        with self._cam_lock:
            cam = self._cam
        if cam is None:
            ok, err = self._open_camera_with_fallback()
            if not ok:
                self._fallback_to_photo(err)
            return

        t0 = time.perf_counter()
        ok, raw_bgr = False, None
        with self._cam_lock:
            if self._cam is not cam:
                return  # camera was released / replaced by an API call meanwhile
            try:
                ok, raw_bgr = cam.read_frame()
            except Exception:  # noqa: BLE001
                ok, raw_bgr = False, None

        if not ok or raw_bgr is None:
            failures[0] += 1
            if failures[0] >= self.config.camera_max_read_failures:
                failures[0] = 0
                self._release_camera()
                ok2, err = self._open_camera_with_fallback()
                if not ok2:
                    self._fallback_to_photo(err)
            else:
                time.sleep(0.03)
            return
        failures[0] = 0

        try:
            out = self._render(raw_bgr, st, live=True)
            now_st = self.sessions.get_state()
            if now_st.mirror_running and now_st.source_mode == "webcam":
                self._record_telemetry(out)
                self._publish_frame(out.output_bgr)
                if now_st.camera_error and now_st.camera_error.startswith(_FRAME_WARNING_PREFIX):
                    self.sessions.update(camera_error=None)
        except Exception as exc:  # noqa: BLE001 - keep the mirror alive, report the problem
            self.sessions.update(camera_error=f"{_FRAME_WARNING_PREFIX}: {exc}")
            time.sleep(0.1)

        elapsed = time.perf_counter() - t0
        if elapsed < min_frame_dt:
            self._stop_event.wait(min_frame_dt - elapsed)

    def _static_step(self, st: Any) -> None:
        """Static studio / uploaded photo: render ONLY when the state changes (idle GPU otherwise)."""
        self._release_camera()
        render_key = (
            st.source_mode,
            self._upload_counter,
            st.top_id,
            st.bottom_id,
            st.view_mode,
            round(st.split_ratio, 2),
            st.render_mode,
        )
        if render_key == self._last_static_render_key:
            self._wake_event.wait(timeout=0.25)
            self._wake_event.clear()
            return
        # Mark as handled BEFORE rendering: a failing render is not retried in a tight loop,
        # only when the user changes something.
        self._last_static_render_key = render_key
        try:
            out = self._render(self._get_static_frame(st.source_mode), st, live=False)
            if self.sessions.get_state().mirror_running:
                self._record_telemetry(out)
                self._publish_frame(out.output_bgr)
                cur_err = self.sessions.get_state().camera_error
                if cur_err and cur_err.startswith(_STATIC_ERROR_PREFIX):
                    self.sessions.update(camera_error=None)
        except Exception as exc:  # noqa: BLE001
            self.sessions.update(camera_error=f"{_STATIC_ERROR_PREFIX}: {exc}")

    # ---- Shutdown ----

    def close(self) -> None:
        """Stop the worker, release the webcam and free the engine (idempotent)."""
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()
        self._wake_event.set()
        with self._frame_cond:
            self._frame_cond.notify_all()
        self._thread.join(timeout=5.0)
        self._release_camera()
        with self._engine_lock:
            engine, self._engine = self._engine, None
        if engine is not None:
            try:
                engine.close()
            except Exception:  # noqa: BLE001
                pass
