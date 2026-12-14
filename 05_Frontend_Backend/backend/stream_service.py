"""Real-time webcam/photo capture and VirtualTryOnEngine streaming service (`stream_service.py`)."""

from __future__ import annotations

import importlib
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    from .application_config import DEFAULT_APP_CONFIG, AppConfig
    from .display_controller import DisplayController
    from .session_manager import SessionManager
    from .voice_controller import VoiceCommandController
except ImportError:
    from application_config import DEFAULT_APP_CONFIG, AppConfig
    from display_controller import DisplayController
    from session_manager import SessionManager
    from voice_controller import VoiceCommandController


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
    ) -> None:
        self.config = config
        self.sessions = session_manager or SessionManager(default_top_id=config.default_top_id)
        self.display = display_controller or DisplayController(config=config)
        self.voice = voice_controller or VoiceCommandController()

        root = Path(config.project_root)
        for p in (root, root / "01_Computer_Vision", root / "03_AI_Models", root / "04_Virtual_TryOn"):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))

        self._tryon_mod = importlib.import_module("04_Virtual_TryOn")
        self._eval_mod = importlib.import_module("model_evaluation")

        self._engine: Any | None = None
        self._engine_lock = threading.RLock()
        self._frame_lock = threading.RLock()
        self._frame_cond = threading.Condition(self._frame_lock)

        self._latest_bgr: np.ndarray | None = None
        self._latest_jpeg: bytes | None = None
        self._frame_seq: int = 0

        # Static studio images (loaded lazily on first need)
        self._adult_bgr: np.ndarray | None = None
        self._kids_bgr: np.ndarray | None = None
        self._uploaded_bgr: np.ndarray | None = None
        self._upload_counter: int = 0

        # Camera + background loop state
        self._cam: Any | None = None
        self._wake_event = threading.Event()
        self._stop_flag = False
        self._last_static_render_key: tuple[Any, ...] | None = None

        if not lazy_engine:
            self._ensure_engine()

        self._thread = threading.Thread(target=self._worker_loop, name="vfr-mirror-worker", daemon=True)
        self._thread.start()

    def _ensure_engine(self) -> Any:
        with self._engine_lock:
            if self._engine is None:
                cfg = self._tryon_mod.TryOnConfig(tps_grid_stride=self.config.tps_grid_stride)
                self._engine = self._tryon_mod.VirtualTryOnEngine(
                    config=cfg,
                    device=self.config.default_device,
                    mirror_live_input=True,
                )
            return self._engine

    @property
    def engine(self) -> Any:
        return self._ensure_engine()

    # ---- Catalog Helpers ----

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
        """Query modesty-filtered catalog with clean pagination and dynamic facet counts."""
        loader = self.engine.loader
        all_items = loader.list_items(hd_only=hd_only)

        # Apply filters cleanly
        filtered = all_items
        if category and category.casefold() != "all":
            cat_cf = category.strip().casefold()
            filtered = [it for it in filtered if it.target_category.casefold() == cat_cf]
        if clothing_type and clothing_type.casefold() != "all":
            ct_cf = clothing_type.strip().casefold()
            filtered = [it for it in filtered if it.clothing_type.casefold() == ct_cf]
        if color and color.casefold() != "all":
            col_cf = color.strip().casefold()
            filtered = [it for it in filtered if col_cf in it.color.casefold()]
        if search:
            q = search.strip().casefold()
            filtered = [
                it
                for it in filtered
                if q in it.product_name.casefold()
                or q in it.article_type.casefold()
                or q in it.color.casefold()
                or q in it.product_id.casefold()
            ]

        total = len(filtered)
        page = filtered[max(0, offset) : max(0, offset) + max(1, min(200, limit))]
        return {
            "total": total,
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
                    "is_hd": it.is_hd,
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
            if it.color:
                c_norm = it.color.strip()
                color_counts[c_norm] = color_counts.get(c_norm, 0) + 1
        top_colors = sorted(color_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:24]
        return {
            "total_items": len(items),
            "hd_only": hd_only,
            "categories": [
                {"name": c, "count": cat_counts.get(c, 0)}
                for c in ("Men", "Women", "Boys", "Girls")
                if cat_counts.get(c, 0) > 0
            ],
            "clothing_types": [
                {"name": t, "count": type_counts.get(t, 0)}
                for t in ("Tops", "Bottoms", "Dresses", "Other")
                if type_counts.get(t, 0) > 0
            ],
            "colors": [{"name": k, "count": v} for k, v in top_colors],
        }

    def resolve_garment_image(self, product_id: str) -> Path | None:
        try:
            item = self.engine.loader.get_item(product_id)
            return item.image_path if item.image_path.is_file() else None
        except Exception:
            return None

    # ---- Source & Camera Control ----

    def _get_static_frame(self, source_mode: str) -> np.ndarray:
        if source_mode == "uploaded" and self._uploaded_bgr is not None:
            return self._uploaded_bgr
        if source_mode == "kids_photo":
            if self._kids_bgr is None and self.config.kids_sample_path.is_file():
                self._kids_bgr = cv2.imread(str(self.config.kids_sample_path))
            if self._kids_bgr is not None:
                return self._kids_bgr
        if self._adult_bgr is None:
            self._adult_bgr = self._eval_mod._find_demo_person_image()
        return self._adult_bgr

    def _open_camera_with_fallback(self) -> tuple[bool, str | None]:
        """Try configured webcam index, falling back across indices 0..2 cleanly."""
        if self._cam is not None:
            return True, None
        from camera_manager import CameraManager
        from vision_config import VisionConfig

        tried = [self.config.camera_index] + [i for i in (0, 1, 2) if i != self.config.camera_index]
        last_err = "No camera device found."
        for idx in tried:
            cam = None
            try:
                cam = CameraManager(
                    config=VisionConfig(
                        camera_index=idx,
                        frame_width=self.config.camera_width,
                        frame_height=self.config.camera_height,
                    )
                )
                cam.open()
                ok, frame = cam.read_frame()
                if ok and frame is not None:
                    self._cam = cam
                    return True, None
                cam.release()
            except Exception as exc:
                last_err = str(exc)
                if cam is not None:
                    try:
                        cam.release()
                    except Exception:
                        pass
        return False, f"Laptop webcam could not be opened ({last_err}). Use Adult/Kids Photo or Upload instead."

    def _release_camera(self) -> None:
        if self._cam is not None:
            try:
                self._cam.release()
            except Exception:
                pass
            self._cam = None

    def start_mirror(self, source_mode: str = "webcam") -> dict[str, Any]:
        """Start the mirror in webcam, adult_photo, kids_photo, or uploaded mode."""
        if source_mode == "webcam":
            ok, err = self._open_camera_with_fallback()
            if not ok:
                # Gracefully stay responsive and inform the user clearly without crashing
                state = self.sessions.update(
                    mirror_running=True,
                    source_mode="adult_photo",
                    camera_available=False,
                    camera_error=err,
                )
                self._last_static_render_key = None
                self._wake_event.set()
                return state
            state = self.sessions.update(
                mirror_running=True,
                source_mode="webcam",
                camera_available=True,
                camera_error=None,
            )
        else:
            self._release_camera()
            state = self.sessions.update(
                mirror_running=True,
                source_mode=source_mode,
                camera_error=None,
            )
            self._last_static_render_key = None

        self.engine.reset_session()
        self._wake_event.set()
        return state

    def stop_mirror(self) -> dict[str, Any]:
        """Stop live capture & release webcam immediately so CPU/GPU drop to 0%."""
        self._release_camera()
        self._last_static_render_key = None
        state = self.sessions.update(
            mirror_running=False,
            active_engine_mode="idle",
            live_fps=0.0,
        )
        self._wake_event.set()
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
        """Select a garment into its matching slot (supports simultaneous Top + Bottom Full Outfits!)."""
        cur = self.sessions.get_state()
        new_top = cur.top_id
        new_bottom = cur.bottom_id

        if clear_slot == "top":
            new_top = None
        elif clear_slot == "bottom":
            new_bottom = None
        elif clear_slot == "all":
            new_top, new_bottom = None, None
        elif product_id is not None:
            item = self.engine.loader.get_item(product_id)
            if slot == "bottom" or (slot is None and item.clothing_type == "Bottoms"):
                new_bottom = item.product_id
            else:
                new_top = item.product_id
        else:
            if top_id is not None:
                new_top = top_id or None
            if bottom_id is not None:
                new_bottom = bottom_id or None

        self.engine.reset_session()
        self._last_static_render_key = None
        state = self.sessions.update(top_id=new_top, bottom_id=new_bottom)
        self._wake_event.set()
        return state

    def step_garment(self, direction: int = 1) -> dict[str, Any]:
        """Step Next (+1) or Previous (-1) through the currently active catalog filter."""
        st = self.sessions.get_state()
        res = self.get_catalog_items(
            category=st.filter_category,
            clothing_type=st.filter_clothing_type,
            color=st.filter_color,
            hd_only=st.filter_hd_only,
            limit=200,
        )
        items = res["items"]
        if not items:
            items = self.get_catalog_items(hd_only=True, limit=200)["items"]
        if not items:
            return self.sessions.snapshot()

        ids = [it["product_id"] for it in items]
        active_ref = st.bottom_id if st.filter_clothing_type == "Bottoms" else (st.top_id or st.bottom_id)
        if active_ref in ids:
            idx = (ids.index(active_ref) + (1 if direction >= 0 else -1)) % len(ids)
        else:
            idx = 0
        return self.select_garment(product_id=ids[idx])

    def set_uploaded_photo(self, image_bytes: bytes) -> dict[str, Any]:
        """Decode an uploaded user photo and immediately render the active garment/outfit onto it."""
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            raise ValueError("Uploaded file is not a valid PNG/JPEG image.")
        # Cap giant phone uploads smoothly to max 960px side
        h, w = bgr.shape[:2]
        if max(h, w) > 960:
            s = 960.0 / float(max(h, w))
            bgr = cv2.resize(bgr, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA)
        self._uploaded_bgr = bgr
        self._upload_counter += 1
        return self.start_mirror(source_mode="uploaded")

    def capture_snapshot(self) -> dict[str, Any]:
        """Save the latest rendered Virtual Mirror frame to snapshots/."""
        with self._frame_lock:
            bgr = None if self._latest_bgr is None else self._latest_bgr.copy()
        st = self.sessions.get_state()
        if bgr is None:
            # Force one render of current static photo if mirror hasn't rendered yet
            out = self.render_once_sync()
            bgr = out.output_bgr
        gids = [x for x in (st.top_id, st.bottom_id) if x]
        return self.display.save_snapshot(bgr, garment_ids=gids, view_mode=st.view_mode)

    def execute_voice_command(self, transcript: str) -> dict[str, Any]:
        """Parse and execute a spoken English or Arabic command on the live session."""
        act = self.voice.parse_command(transcript)
        snapshot_info = None
        if act.action == "next":
            self.step_garment(+1)
        elif act.action == "prev":
            self.step_garment(-1)
        elif act.action == "start_mirror":
            self.start_mirror(source_mode=act.params.get("source_mode", "webcam"))
        elif act.action == "stop_mirror":
            self.stop_mirror()
        elif act.action == "reset":
            self.select_garment(clear_slot="all")
        elif act.action == "set_view":
            self.sessions.update(view_mode=act.params["view_mode"], fullscreen_mirror=False)
            self._last_static_render_key = None
            self._wake_event.set()
        elif act.action == "toggle_fullscreen":
            self.sessions.update(fullscreen_mirror=bool(act.params.get("fullscreen", True)))
        elif act.action == "set_render_mode":
            self.sessions.update(render_mode=act.params["render_mode"])
            self._last_static_render_key = None
            self._wake_event.set()
        elif act.action == "set_category":
            self.sessions.update(filter_category=act.params["category"])
            self.step_garment(+1)
        elif act.action == "set_type":
            self.sessions.update(filter_clothing_type=act.params["clothing_type"])
            self.step_garment(+1)
        elif act.action == "set_color":
            self.sessions.update(filter_color=act.params["color"])
            self.step_garment(+1)
        elif act.action == "snapshot":
            snapshot_info = self.capture_snapshot()

        state = self.sessions.update(
            last_voice_transcript=act.transcript,
            last_voice_action=act.message,
        )
        return {
            "voice_action": act.to_dict(),
            "state": state,
            "snapshot": snapshot_info,
        }

    # ---- Frame Production & MJPEG Streaming ----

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

    def render_once_sync(self) -> Any:
        """Render a single synchronous frame for tests or immediate first-paint preview."""
        st = self.sessions.get_state()
        src_mode = "adult_photo" if st.source_mode == "webcam" and self._cam is None else st.source_mode
        frame_bgr = self._get_static_frame(src_mode)
        out = self.engine.process_frame(
            frame_bgr,
            top_id=st.top_id,
            bottom_id=st.bottom_id,
            live_mode=False,
            use_ai=(st.render_mode == "ai"),
            view_mode=st.view_mode,
            split_ratio=st.split_ratio,
        )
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
        self._publish_frame(out.output_bgr)
        return out

    def get_latest_jpeg(self) -> bytes:
        with self._frame_lock:
            if self._latest_jpeg is not None:
                return self._latest_jpeg
        self.render_once_sync()
        with self._frame_lock:
            assert self._latest_jpeg is not None
            return self._latest_jpeg

    def iter_mjpeg_frames(self):
        """Blocking generator yielding MJPEG multipart chunks cleanly for StreamingResponse."""
        last_seq = -1
        # Always send an immediate initial frame so <img> renders instantaneously
        first_jpg = self.get_latest_jpeg()
        with self._frame_lock:
            last_seq = self._frame_seq
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + first_jpg + b"\r\n"

        while not self._stop_flag:
            with self._frame_cond:
                self._frame_cond.wait_for(
                    lambda: self._frame_seq != last_seq or self._stop_flag,
                    timeout=0.5,
                )
                if self._stop_flag:
                    break
                if self._frame_seq == last_seq or self._latest_jpeg is None:
                    continue
                jpg = self._latest_jpeg
                last_seq = self._frame_seq
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"

    def _worker_loop(self) -> None:
        min_frame_dt = 1.0 / max(1.0, float(self.config.target_stream_fps))
        while not self._stop_flag:
            st = self.sessions.get_state()
            if not st.mirror_running:
                self._release_camera()
                self._wake_event.wait(timeout=0.25)
                self._wake_event.clear()
                continue

            if st.source_mode == "webcam":
                if self._cam is None:
                    ok, err = self._open_camera_with_fallback()
                    if not ok:
                        self.sessions.update(
                            source_mode="adult_photo",
                            camera_available=False,
                            camera_error=err,
                        )
                        continue
                t0 = time.perf_counter()
                try:
                    ok, raw_bgr = self._cam.read_frame()
                    if not ok or raw_bgr is None:
                        time.sleep(0.03)
                        continue
                    out = self.engine.process_frame(
                        raw_bgr,
                        top_id=st.top_id,
                        bottom_id=st.bottom_id,
                        live_mode=True,
                        use_ai=(st.render_mode == "ai"),
                        view_mode=st.view_mode,
                        split_ratio=st.split_ratio,
                    )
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
                    self._publish_frame(out.output_bgr)
                except Exception as exc:
                    self.sessions.update(camera_error=f"Frame processing warning: {exc}")
                    time.sleep(0.1)

                elapsed = time.perf_counter() - t0
                if elapsed < min_frame_dt:
                    time.sleep(min_frame_dt - elapsed)
            else:
                # Static Studio / Uploaded photo: render ONLY when state changes (0% idle GPU!)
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
                if render_key != self._last_static_render_key:
                    try:
                        src_bgr = self._get_static_frame(st.source_mode)
                        out = self.engine.process_frame(
                            src_bgr,
                            top_id=st.top_id,
                            bottom_id=st.bottom_id,
                            live_mode=False,
                            use_ai=(st.render_mode == "ai"),
                            view_mode=st.view_mode,
                            split_ratio=st.split_ratio,
                        )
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
                        self._publish_frame(out.output_bgr)
                        self._last_static_render_key = render_key
                    except Exception as exc:
                        self.sessions.update(camera_error=f"Static render error: {exc}")
                        time.sleep(0.2)
                else:
                    self._wake_event.wait(timeout=0.15)
                    self._wake_event.clear()

    def close(self) -> None:
        self._stop_flag = True
        self._wake_event.set()
        with self._frame_cond:
            self._frame_cond.notify_all()
        self._thread.join(timeout=2.0)
        self._release_camera()
        with self._engine_lock:
            if self._engine is not None:
                self._engine.close()
                self._engine = None
