"""Real-time webcam/photo capture and VirtualTryOnEngine streaming service (`stream_service.py`)."""

from __future__ import annotations

import importlib
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    from .application_config import DEFAULT_APP_CONFIG, AppConfig
    from .display_controller import DisplayController
    from .recommendation_engine import FashionRecommendationEngine, analyze_user_tone
    from .session_manager import SessionManager
    from .voice_controller import VoiceCommandController
except ImportError:
    from application_config import DEFAULT_APP_CONFIG, AppConfig
    from display_controller import DisplayController
    from recommendation_engine import FashionRecommendationEngine, analyze_user_tone
    from session_manager import SessionManager
    from voice_controller import VoiceCommandController


class LiveMirrorService:
    """Owns VirtualTryOnEngine, laptop webcam lifecycle, static photos, recommendations, and MJPEG stream."""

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
        self._recommender: FashionRecommendationEngine | None = None
        self._engine_lock = threading.RLock()
        self._frame_lock = threading.RLock()
        self._frame_cond = threading.Condition(self._frame_lock)

        self._latest_bgr: np.ndarray | None = None
        self._latest_raw_bgr: np.ndarray | None = None
        self._latest_jpeg: bytes | None = None
        self._frame_seq: int = 0

        # Static studio images (loaded lazily on first need)
        self._adult_bgr: np.ndarray | None = None
        self._kids_bgr: np.ndarray | None = None
        self._uploaded_bgr: np.ndarray | None = None
        self._upload_counter: int = 0

        # Custom uploaded garments registry
        self._custom_dir = Path(config.custom_garments_dir)
        self._custom_garments: dict[str, dict[str, Any]] = {}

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

    @property
    def recommender(self) -> FashionRecommendationEngine:
        with self._engine_lock:
            if self._recommender is None:
                self._recommender = FashionRecommendationEngine(self.engine.loader)
            return self._recommender

    # ---- Catalog & Custom Garment Helpers ----

    def _resolve_garment_ref(self, gid: str | None) -> Any:
        """Resolve a product_id or custom garment ID into a LoadedGarment or validated product_id."""
        if gid is None:
            return None
        with self._frame_lock:
            custom = self._custom_garments.get(gid)
        if custom is not None:
            return custom["loaded"]
        self.engine.loader.get_item(gid)  # Raises KeyError if unknown
        return gid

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
        with self._frame_lock:
            custom = self._custom_garments.get(product_id)
        if custom is not None:
            p = Path(custom["image_path"])
            return p if p.is_file() else None
        try:
            item = self.engine.loader.get_item(product_id)
            return item.image_path if item.image_path.is_file() else None
        except Exception:
            return None

    def list_custom_garments(self) -> list[dict[str, Any]]:
        with self._frame_lock:
            return [
                {
                    "product_id": g["product_id"],
                    "product_name": g["product_name"],
                    "clothing_type": g["clothing_type"],
                    "image_url": f"/api/catalog/image/{g['product_id']}",
                    "created_at": g["created_at"],
                }
                for g in self._custom_garments.values()
            ]

    def set_uploaded_garment(
        self,
        image_bytes: bytes,
        *,
        clothing_type: str = "Tops",
        name: str | None = None,
    ) -> dict[str, Any]:
        """Decode and register a custom garment PNG/JPG upload and apply it onto the active mirror."""
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        raw = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
        if raw is None or raw.size == 0:
            raise ValueError("Uploaded garment file is not a valid PNG/JPEG/WEBP image.")

        if raw.ndim == 2:
            rgba_or_rgb = cv2.cvtColor(raw, cv2.COLOR_GRAY2RGB)
        elif raw.shape[2] == 4:
            rgba_or_rgb = cv2.cvtColor(raw, cv2.COLOR_BGRA2RGBA)
        else:
            rgba_or_rgb = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2RGB)

        from garment_loader import normalize_clothing_type

        norm_type = normalize_clothing_type(clothing_type)
        gid = f"CUSTOM_{uuid.uuid4().hex[:8].upper()}"
        display_name = (name or "").strip() or f"Custom {norm_type[:-1] if norm_type.endswith('s') else norm_type} ({gid})"

        self._custom_dir.mkdir(parents=True, exist_ok=True)
        save_path = self._custom_dir / f"{gid}.png"
        loaded = self.engine.loader.load_from_array(
            rgba_or_rgb,
            clothing_type=norm_type,
            metadata={"product_id": gid, "product_name": display_name, "custom": True},
        )
        cv2.imwrite(str(save_path), cv2.cvtColor(loaded.rgba, cv2.COLOR_RGBA2BGRA))

        entry = {
            "product_id": gid,
            "product_name": display_name,
            "clothing_type": norm_type,
            "image_path": save_path,
            "loaded": loaded,
            "created_at": time.time(),
        }
        with self._frame_lock:
            if len(self._custom_garments) >= 24:
                oldest_key = next(iter(self._custom_garments))
                self._custom_garments.pop(oldest_key, None)
            self._custom_garments[gid] = entry

        cur = self.sessions.get_state()
        if norm_type == "Bottoms":
            new_top, new_bottom = cur.top_id, gid
        else:
            new_top, new_bottom = gid, cur.bottom_id

        self.engine.reset_session()
        self._last_static_render_key = None
        state = self.sessions.update(top_id=new_top, bottom_id=new_bottom, last_selected_id=gid)
        self._wake_event.set()
        return {
            "garment": {
                "product_id": gid,
                "product_name": display_name,
                "clothing_type": norm_type,
                "image_url": f"/api/catalog/image/{gid}",
            },
            "state": state,
        }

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
        if source_mode == "uploaded" and self._uploaded_bgr is None:
            raise ValueError("No photo uploaded yet. Please upload a person image via /api/tryon/upload first.")

        if source_mode == "webcam":
            ok, err = self._open_camera_with_fallback()
            if not ok:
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
        with self._frame_cond:
            self._frame_cond.notify_all()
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
        last_sel = cur.last_selected_id

        if clear_slot == "top":
            new_top = None
            last_sel = new_bottom
        elif clear_slot == "bottom":
            new_bottom = None
            last_sel = new_top
        elif clear_slot == "all":
            new_top, new_bottom, last_sel = None, None, None
        elif product_id is not None:
            with self._frame_lock:
                custom = self._custom_garments.get(product_id)
            if custom is not None:
                ctype = custom["clothing_type"]
                pid = custom["product_id"]
            else:
                item = self.engine.loader.get_item(product_id)
                ctype = item.clothing_type
                pid = item.product_id
            if slot == "bottom" or (slot is None and ctype == "Bottoms"):
                new_bottom = pid
            else:
                new_top = pid
            last_sel = pid
        else:
            if top_id is not None:
                if top_id:
                    self._resolve_garment_ref(top_id)
                new_top = top_id or None
                last_sel = new_top or new_bottom
            if bottom_id is not None:
                if bottom_id:
                    self._resolve_garment_ref(bottom_id)
                new_bottom = bottom_id or None
                if bottom_id:
                    last_sel = bottom_id

        self.engine.reset_session()
        self._last_static_render_key = None
        state = self.sessions.update(top_id=new_top, bottom_id=new_bottom, last_selected_id=last_sel)
        self._wake_event.set()
        return state

    def step_garment(self, direction: int = 1) -> dict[str, Any]:
        """Step Next (+1) or Previous (-1) cleanly through ALL items matching the active catalog filter."""
        st = self.sessions.get_state()
        items = self.engine.loader.list_items(
            target_category=None if st.filter_category == "All" else st.filter_category,
            clothing_type=None if st.filter_clothing_type == "All" else st.filter_clothing_type,
            color=None if st.filter_color == "All" else st.filter_color,
            hd_only=st.filter_hd_only,
        )
        if not items:
            items = self.engine.loader.list_items(hd_only=True)
        if not items:
            return self.sessions.snapshot()

        ids = [it.product_id for it in items]
        if st.filter_clothing_type == "Bottoms":
            active_ref = st.bottom_id
        elif st.filter_clothing_type in ("Tops", "Dresses"):
            active_ref = st.top_id
        else:
            active_ref = st.last_selected_id or st.top_id or st.bottom_id

        if active_ref in ids:
            idx = (ids.index(active_ref) + (1 if direction >= 0 else -1)) % len(ids)
        else:
            idx = 0 if direction >= 0 else len(ids) - 1
        return self.select_garment(product_id=ids[idx])

    def set_uploaded_photo(self, image_bytes: bytes) -> dict[str, Any]:
        """Decode an uploaded user photo and immediately render the active garment/outfit onto it."""
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            raise ValueError("Uploaded file is not a valid PNG/JPEG image.")
        h, w = bgr.shape[:2]
        if max(h, w) > 960:
            s = 960.0 / float(max(h, w))
            bgr = cv2.resize(bgr, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA)
        self._uploaded_bgr = bgr
        self._upload_counter += 1
        return self.start_mirror(source_mode="uploaded")

    def render_image_once(
        self,
        person_bytes: bytes,
        *,
        top_id: str | None = None,
        bottom_id: str | None = None,
        garment_bytes: bytes | None = None,
        garment_type: str = "Tops",
        view_mode: str = "mirror",
        render_mode: str = "ai",
        split_ratio: float = 0.5,
    ) -> tuple[bytes, dict[str, Any]]:
        """Stateless single-shot Virtual Try-On render (for evaluation/API consumers without mutating session)."""
        arr = np.frombuffer(person_bytes, dtype=np.uint8)
        person_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if person_bgr is None or person_bgr.size == 0:
            raise ValueError("Invalid person image.")
        h, w = person_bgr.shape[:2]
        if max(h, w) > 960:
            s = 960.0 / float(max(h, w))
            person_bgr = cv2.resize(
                person_bgr, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA
            )

        top_ref = self._resolve_garment_ref(top_id) if top_id else None
        bottom_ref = self._resolve_garment_ref(bottom_id) if bottom_id else None

        if garment_bytes:
            g_arr = np.frombuffer(garment_bytes, dtype=np.uint8)
            g_raw = cv2.imdecode(g_arr, cv2.IMREAD_UNCHANGED)
            if g_raw is None or g_raw.size == 0:
                raise ValueError("Invalid garment image.")
            if g_raw.ndim == 2:
                g_rgb = cv2.cvtColor(g_raw, cv2.COLOR_GRAY2RGB)
            elif g_raw.shape[2] == 4:
                g_rgb = cv2.cvtColor(g_raw, cv2.COLOR_BGRA2RGBA)
            else:
                g_rgb = cv2.cvtColor(g_raw[:, :, :3], cv2.COLOR_BGR2RGB)
            from garment_loader import normalize_clothing_type

            nt = normalize_clothing_type(garment_type)
            loaded_custom = self.engine.loader.load_from_array(
                g_rgb, clothing_type=nt, metadata={"product_id": "STATELESS_CUSTOM"}
            )
            if nt == "Bottoms":
                bottom_ref = loaded_custom
            else:
                top_ref = loaded_custom

        out = self.engine.process_frame(
            person_bgr,
            top_id=top_ref,
            bottom_id=bottom_ref,
            live_mode=False,
            use_ai=(render_mode == "ai"),
            view_mode=view_mode,
            split_ratio=split_ratio,
        )
        ok, buf = cv2.imencode(".jpg", out.output_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(self.config.jpeg_quality)])
        if not ok:
            raise RuntimeError("Failed to encode rendered image.")
        meta = {
            "person_detected": out.person_detected,
            "active_garment_ids": out.active_garment_ids,
            "active_mode": out.active_mode,
            "device_used": out.device_used,
            "precision_used": out.precision_used,
            "total_latency_ms": out.total_latency_ms,
            "stage_timings_ms": out.stage_timings_ms,
            "body_profile": out.metadata.get("body_profile", {}),
        }
        return buf.tobytes(), meta

    def capture_snapshot(self) -> dict[str, Any]:
        """Save the latest rendered Virtual Mirror frame to snapshots/."""
        with self._frame_lock:
            bgr = None if self._latest_bgr is None else self._latest_bgr.copy()
        st = self.sessions.get_state()
        if bgr is None:
            out = self.render_once_sync()
            bgr = out.output_bgr
        gids = [x for x in (st.top_id, st.bottom_id) if x]
        return self.display.save_snapshot(bgr, garment_ids=gids, view_mode=st.view_mode)

    # ---- Personalized Fashion Recommendations ----

    def _current_user_tone(self) -> dict[str, Any]:
        with self._frame_lock:
            raw = None if self._latest_raw_bgr is None else self._latest_raw_bgr.copy()
        if raw is None:
            st = self.sessions.get_state()
            src_mode = "adult_photo" if st.source_mode == "webcam" else st.source_mode
            raw = self._get_static_frame(src_mode)
        return analyze_user_tone(raw)

    def get_recommendations(
        self,
        *,
        top_id: str | None = None,
        bottom_id: str | None = None,
        category: str | None = None,
        occasion: str = "all",
        hd_only: bool = True,
        limit: int = 6,
    ) -> dict[str, Any]:
        st = self.sessions.get_state()
        eff_top = top_id if top_id is not None else st.top_id
        eff_bottom = bottom_id if bottom_id is not None else st.bottom_id
        eff_cat = category if category is not None else st.filter_category
        return self.recommender.recommend_complementary(
            active_top_id=eff_top,
            active_bottom_id=eff_bottom,
            category=eff_cat,
            occasion=occasion,
            hd_only=hd_only,
            limit=limit,
            body_profile=st.body_profile,
            user_tone=self._current_user_tone(),
        )

    def get_outfit_recommendations(
        self,
        *,
        category: str | None = None,
        occasion: str = "all",
        color: str | None = None,
        hd_only: bool = True,
        limit: int = 5,
    ) -> dict[str, Any]:
        st = self.sessions.get_state()
        eff_cat = category if category is not None else st.filter_category
        return self.recommender.recommend_outfits(
            category=eff_cat,
            occasion=occasion,
            preferred_color=color,
            hd_only=hd_only,
            limit=limit,
            body_profile=st.body_profile,
            user_tone=self._current_user_tone(),
        )

    def get_similar_garments(self, product_id: str, *, hd_only: bool = False, limit: int = 6) -> dict[str, Any]:
        return self.recommender.recommend_similar(product_id, hd_only=hd_only, limit=limit)

    def apply_recommended_outfit(
        self,
        *,
        top_id: str | None = None,
        bottom_id: str | None = None,
        category: str | None = None,
        occasion: str = "all",
        hd_only: bool = True,
    ) -> dict[str, Any]:
        """Apply an explicit recommended outfit or auto-select the #1 personalized outfit."""
        chosen_outfit: dict[str, Any] | None = None
        if not top_id and not bottom_id:
            rec = self.get_outfit_recommendations(
                category=category, occasion=occasion, hd_only=hd_only, limit=1
            )
            outfits = rec.get("outfits", [])
            if not outfits and hd_only:
                rec = self.get_outfit_recommendations(
                    category=category, occasion=occasion, hd_only=False, limit=1
                )
                outfits = rec.get("outfits", [])
            if outfits:
                chosen_outfit = outfits[0]
                top_id = chosen_outfit["top"]["product_id"]
                bottom_id = chosen_outfit["bottom"]["product_id"]

        state = self.select_garment(top_id=top_id, bottom_id=bottom_id)
        return {"applied_outfit": chosen_outfit, "state": state}

    # ---- Voice Command Execution ----

    def execute_voice_command(self, transcript: str) -> dict[str, Any]:
        """Parse and execute a spoken English or Arabic command on the live session."""
        act = self.voice.parse_command(transcript)
        snapshot_info = None
        recommended_info = None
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
        elif act.action == "recommend_outfit":
            st = self.sessions.get_state()
            cat = None if st.filter_category == "All" else st.filter_category
            if not cat and st.source_mode == "kids_photo":
                cat = "Boys"
            recommended_info = self.apply_recommended_outfit(category=cat, hd_only=st.filter_hd_only).get("applied_outfit")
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
            "recommendation": recommended_info,
        }

    # ---- System & Diagnostics Info ----

    def get_system_info(self) -> dict[str, Any]:
        """Report hardware, MediaPipe weights, neural checkpoints, and catalog availability."""
        root = Path(self.config.project_root)
        pretrained = root / "Models" / "pretrained"
        checkpoints = root / "Models" / "checkpoints"

        pretrained_files = {
            "selfie_segmenter": (pretrained / "selfie_segmenter.tflite").is_file(),
            "selfie_multiclass": (pretrained / "selfie_multiclass_256x256.tflite").is_file(),
            "pose_landmarker_full": (pretrained / "pose_landmarker_full.task").is_file(),
        }
        refiner_ckpt = (checkpoints / "tryon_refiner_best.pt").is_file()

        cuda_info: dict[str, Any] = {"cuda_available": False, "gpu_name": "CPU"}
        try:
            import torch

            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                cuda_info = {
                    "cuda_available": True,
                    "gpu_name": str(props.name),
                    "total_vram_gb": round(props.total_memory / (1024.0**3), 2),
                }
        except Exception:
            pass

        eng_status = self._engine.get_status() if self._engine is not None else {}
        catalog_total = len(self.engine.loader.list_items(hd_only=False))
        catalog_hd = len(self.engine.loader.list_items(hd_only=True))
        st = self.sessions.snapshot()
        return {
            "python_version": sys.version.split()[0],
            "engine_initialized": self._engine is not None,
            "engine_status": eng_status,
            "hardware": cuda_info,
            "models": {
                "pretrained": pretrained_files,
                "tryon_refiner_checkpoint": refiner_ckpt,
            },
            "catalog": {
                "total_items": catalog_total,
                "hd_studio_items": catalog_hd,
                "custom_garments": len(self._custom_garments),
            },
            "snapshots_count": len(self.display.list_snapshots(limit=100)),
            "session": st,
        }

    # ---- Frame Production & MJPEG Streaming ----

    def _publish_frame(self, bgr: np.ndarray, raw_bgr: np.ndarray | None = None) -> None:
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(self.config.jpeg_quality)])
        if not ok:
            return
        jpg = buf.tobytes()
        with self._frame_cond:
            self._latest_bgr = bgr
            if raw_bgr is not None:
                self._latest_raw_bgr = raw_bgr
            self._latest_jpeg = jpg
            self._frame_seq += 1
            self._frame_cond.notify_all()

    def _record_engine_telemetry(self, out: Any) -> None:
        eng_st = self.engine.get_status() if self._engine is not None else {}
        ai_err = eng_st.get("ai_error")
        self.sessions.update_telemetry(
            person_detected=out.person_detected,
            active_engine_mode=out.active_mode,
            device_used=out.device_used,
            precision_used=out.precision_used,
            live_fps=out.live_fps,
            total_latency_ms=out.total_latency_ms,
            peak_vram_mb=out.peak_vram_mb,
            stage_timings_ms=out.stage_timings_ms,
            body_profile=out.metadata.get("body_profile", {}),
            ai_available=(ai_err is None and bool(eng_st.get("ai_enabled", True))),
            ai_error=ai_err,
        )

    def render_once_sync(self) -> Any:
        """Render a single synchronous frame for tests or immediate first-paint preview."""
        st = self.sessions.get_state()
        src_mode = "adult_photo" if st.source_mode == "webcam" and self._cam is None else st.source_mode
        frame_bgr = self._get_static_frame(src_mode)
        out = self.engine.process_frame(
            frame_bgr,
            top_id=self._resolve_garment_ref(st.top_id),
            bottom_id=self._resolve_garment_ref(st.bottom_id),
            live_mode=False,
            use_ai=(st.render_mode == "ai"),
            view_mode=st.view_mode,
            split_ratio=st.split_ratio,
        )
        self._record_engine_telemetry(out)
        self._publish_frame(out.output_bgr, raw_bgr=frame_bgr)
        return out

    def get_latest_jpeg(self) -> bytes:
        with self._frame_lock:
            if self._latest_jpeg is not None:
                return self._latest_jpeg
        self.render_once_sync()
        with self._frame_lock:
            assert self._latest_jpeg is not None
            return self._latest_jpeg

    def get_frame_seq(self) -> int:
        with self._frame_lock:
            return self._frame_seq

    def wait_for_next_jpeg(self, last_seq: int, timeout: float = 0.35) -> tuple[int, bytes | None]:
        """Block briefly on condition variable until a new frame sequence arrives or timeout expires."""
        with self._frame_cond:
            self._frame_cond.wait_for(
                lambda: self._frame_seq != last_seq or self._stop_flag,
                timeout=timeout,
            )
            if self._stop_flag or self._frame_seq == last_seq or self._latest_jpeg is None:
                return last_seq, None
            return self._frame_seq, self._latest_jpeg

    def iter_mjpeg_frames(self):
        """Blocking MJPEG generator that terminates cleanly when mirror stops or service closes."""
        first_jpg = self.get_latest_jpeg()
        last_seq = self.get_frame_seq()
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + first_jpg + b"\r\n"

        idle_cycles = 0
        while not self._stop_flag:
            new_seq, jpg = self.wait_for_next_jpeg(last_seq, timeout=0.35)
            if self._stop_flag:
                break
            if jpg is not None:
                last_seq = new_seq
                idle_cycles = 0
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            elif not self.sessions.get_state().mirror_running:
                idle_cycles += 1
                if idle_cycles >= 3:
                    break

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
                        top_id=self._resolve_garment_ref(st.top_id),
                        bottom_id=self._resolve_garment_ref(st.bottom_id),
                        live_mode=True,
                        use_ai=(st.render_mode == "ai"),
                        view_mode=st.view_mode,
                        split_ratio=st.split_ratio,
                    )
                    self._record_engine_telemetry(out)
                    self._publish_frame(out.output_bgr, raw_bgr=raw_bgr)
                except Exception as exc:
                    self.sessions.update(camera_error=f"Frame processing warning: {exc}")
                    time.sleep(0.1)

                elapsed = time.perf_counter() - t0
                if elapsed < min_frame_dt:
                    time.sleep(min_frame_dt - elapsed)
            else:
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
                            top_id=self._resolve_garment_ref(st.top_id),
                            bottom_id=self._resolve_garment_ref(st.bottom_id),
                            live_mode=False,
                            use_ai=(st.render_mode == "ai"),
                            view_mode=st.view_mode,
                            split_ratio=st.split_ratio,
                        )
                        self._record_engine_telemetry(out)
                        self._publish_frame(out.output_bgr, raw_bgr=src_bgr)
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
