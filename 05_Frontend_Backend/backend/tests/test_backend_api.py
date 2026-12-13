"""Unit and end-to-end integration tests for 05_Frontend_Backend."""

from __future__ import annotations

import asyncio
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parents[1]
for p in (PROJECT_ROOT, BACKEND_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from application_config import AppConfig  # noqa: E402
from display_controller import DisplayController  # noqa: E402
from main import create_app  # noqa: E402
from session_manager import SessionManager  # noqa: E402
from stream_service import LiveMirrorService  # noqa: E402
from voice_controller import VoiceCommandController  # noqa: E402


# ---------------------------------------------------------------------------
# Unit tests: VoiceCommandController
# ---------------------------------------------------------------------------


def test_voice_controller_english_arabic_and_word_boundaries() -> None:
    vc = VoiceCommandController()

    # Whole-word check: "stop" / "laptop" must NOT falsely match "top" filter
    a_stop = vc.parse_command("stop camera")
    assert a_stop.action == "stop_mirror"

    a_laptop = vc.parse_command("turn off my laptop")
    assert a_laptop.action == "unknown"

    # Arabic normalization + prefixes
    a_next = vc.parse_command("اللّي بعده")
    assert a_next.action == "next"

    a_combo = vc.parse_command("عاوز بنطلون رجالي كحلي")
    assert a_combo.action == "set_filters"
    assert a_combo.params == {"clothing_type": "Bottoms", "category": "Men", "color": "Navy"}

    a_combo_en = vc.parse_command("show me men navy pants")
    assert a_combo_en.action == "set_filters"
    assert a_combo_en.params == {"clothing_type": "Bottoms", "category": "Men", "color": "Navy"}

    a_exit_fs = vc.parse_command("صغر الشاشة")
    assert a_exit_fs.action == "toggle_fullscreen"
    assert a_exit_fs.params["fullscreen"] is False

    a_cat = vc.parse_command("ارجع للكتالوج")
    assert a_cat.action == "show_catalog"

    assert len(vc.supported_commands()) >= 10


# ---------------------------------------------------------------------------
# Unit tests: SessionManager & DisplayController
# ---------------------------------------------------------------------------


def test_session_manager_validation_and_client_isolation() -> None:
    sm = SessionManager(default_top_id="HDM_W01")
    with pytest.raises(ValueError):
        sm.update(source_mode="invalid_cam")
    with pytest.raises(ValueError):
        sm.update(view_mode="panorama")
    with pytest.raises(ValueError):
        sm.update(split_ratio="nan")

    snap = sm.update_client_view(
        split_ratio=0.99,  # clamped to 0.90
        filter_category="men",  # canonicalized to "Men"
        mirror_running=True,  # ignored: not client-mutable
        live_fps=999.0,  # ignored: telemetry owned by backend
    )
    assert snap["split_ratio"] == 0.9
    assert snap["filter_category"] == "Men"
    assert snap["mirror_running"] is False
    assert snap["live_fps"] == 0.0


def test_display_controller_snapshots_and_traversal_defense(tmp_path: Path) -> None:
    cfg = AppConfig(snapshots_dir=tmp_path / "snaps")
    dc = DisplayController(config=cfg)
    with pytest.raises(ValueError):
        dc.save_snapshot(np.empty((0, 0, 3), dtype=np.uint8))

    frame = np.full((80, 80, 3), 180, dtype=np.uint8)
    s1 = dc.save_snapshot(frame, garment_ids=["HDM_W01"], view_mode="mirror")
    s2 = dc.save_snapshot(frame, garment_ids=["HDM_W01", "HDM_B01"], view_mode="split")
    assert s1["filename"] != s2["filename"]
    assert dc.resolve_snapshot_path(s1["filename"]) is not None
    assert dc.resolve_snapshot_path("../secret.png") is None
    assert dc.resolve_snapshot_path("missing.png") is None


# ---------------------------------------------------------------------------
# Unit tests: LiveMirrorService camera fallback, slot rules & MJPEG stream
# ---------------------------------------------------------------------------


@dataclass
class _FakeItem:
    product_id: str
    product_name: str
    target_category: str
    clothing_type: str
    article_type: str
    color: str
    image_path: Path
    is_hd: bool = True


class _FakeLoader:
    def __init__(self, tmp_path: Path) -> None:
        img_p = tmp_path / "g.png"
        cv2.imwrite(str(img_p), np.full((64, 64, 3), 120, dtype=np.uint8))
        self._items = [
            _FakeItem("T1", "Navy Sweater", "Men", "Tops", "Sweaters", "Navy", img_p),
            _FakeItem("B1", "Indigo Jeans", "Men", "Bottoms", "Jeans", "Navy", img_p),
            _FakeItem("D1", "Emerald Dress", "Women", "Dresses", "Dresses", "Green", img_p),
        ]
        self._by_id = {it.product_id: it for it in self._items}

    def list_items(self, hd_only: bool = True) -> list[_FakeItem]:
        return list(self._items)

    def get_item(self, pid: str) -> _FakeItem:
        if pid not in self._by_id:
            raise KeyError(pid)
        return self._by_id[pid]


class _FakeEngine:
    def __init__(self, tmp_path: Path) -> None:
        self.loader = _FakeLoader(tmp_path)
        self.resets = 0

    def reset_session(self) -> None:
        self.resets += 1

    def process_frame(self, frame_bgr: np.ndarray, **kwargs) -> SimpleNamespace:
        return SimpleNamespace(
            output_bgr=frame_bgr.copy(),
            person_detected=True,
            active_mode="mock_ai",
            device_used="cpu",
            precision_used="fp32",
            live_fps=20.0,
            total_latency_ms=5.0,
            peak_vram_mb=0.0,
            stage_timings_ms={"cv_ms": 1.0, "warp_ms": 2.0, "render_ai_ms": 2.0},
        )

    def close(self) -> None:
        pass


class _MockCamera:
    def __init__(self, ok: bool = True) -> None:
        self.ok = ok
        self.released = False

    def read_frame(self):
        if not self.ok:
            return False, None
        return True, np.full((120, 160, 3), 200, dtype=np.uint8)

    def release(self) -> None:
        self.released = True


def test_live_mirror_service_mock_camera_slots_and_mjpeg(tmp_path: Path) -> None:
    created_cams: list[_MockCamera] = []

    def cam_factory(idx: int):
        if idx == 0:
            raise RuntimeError("index 0 busy")
        cam = _MockCamera(ok=True)
        created_cams.append(cam)
        return cam

    cfg = AppConfig(snapshots_dir=tmp_path / "snaps", default_top_id="T1")
    svc = LiveMirrorService(
        config=cfg,
        lazy_engine=False,
        engine_factory=lambda: _FakeEngine(tmp_path),
        camera_factory=cam_factory,
        adult_image_provider=lambda: np.full((120, 160, 3), 210, dtype=np.uint8),
    )
    try:
        # Webcam fallback from index 0 -> index 1
        st = svc.start_mirror("webcam")
        assert st["mirror_running"] is True
        assert st["source_mode"] == "webcam"
        assert st["camera_available"] is True
        assert svc.camera_open

        # Stop mirror releases camera handle immediately
        st_stop = svc.stop_mirror()
        assert st_stop["mirror_running"] is False
        assert not svc.camera_open
        assert created_cams[0].released is True

        # Mutual exclusion between Dress and Bottoms + slot mismatch guard
        svc.select_garment(product_id="B1")
        assert svc.sessions.get_state().bottom_id == "B1"
        svc.select_garment(product_id="D1")
        assert svc.sessions.get_state().top_id == "D1"
        assert svc.sessions.get_state().bottom_id is None
        with pytest.raises(ValueError):
            svc.select_garment(product_id="B1", slot="top")

        # Async MJPEG generator produces multipart JPEG frame cleanly
        async def _read_one() -> bytes:
            gen = svc.mjpeg_stream()
            try:
                return await anext(gen)
            finally:
                await gen.aclose()

        chunk = asyncio.run(_read_one())
        assert chunk.startswith(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ")
        assert b"\xff\xd8" in chunk  # JPEG SOI marker
    finally:
        svc.close()


def test_live_mirror_service_falls_back_when_all_cameras_fail(tmp_path: Path) -> None:
    def failing_cam(_idx: int):
        raise RuntimeError("no webcam")

    cfg = AppConfig(snapshots_dir=tmp_path / "snaps", default_top_id="T1")
    svc = LiveMirrorService(
        config=cfg,
        lazy_engine=False,
        engine_factory=lambda: _FakeEngine(tmp_path),
        camera_factory=failing_cam,
        adult_image_provider=lambda: np.full((120, 160, 3), 210, dtype=np.uint8),
    )
    try:
        st = svc.start_mirror("webcam")
        assert st["mirror_running"] is True
        assert st["camera_available"] is False
        assert st["source_mode"] == "adult_photo"
        assert st["camera_error"] is not None
    finally:
        svc.close()


# ---------------------------------------------------------------------------
# Full E2E integration test with real VirtualTryOnEngine & FastAPI routes
# ---------------------------------------------------------------------------


def test_full_backend_rest_voice_snapshot_and_websocket(tmp_path: Path) -> None:
    """Verify full 05_Frontend_Backend API + 04_Virtual_TryOn integration end-to-end."""
    cfg = AppConfig(snapshots_dir=tmp_path / "snapshots")
    app = create_app(config=cfg, lazy_engine=True)

    with TestClient(app) as client:
        # 1. Health & HTML UI served cleanly
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_idx = client.get("/")
        assert r_idx.status_code == 200
        assert "ATELIER" in r_idx.text

        # 2. Catalog & Filters (All 4 categories + Bottoms + Colors + Modesty enforced)
        r_filters = client.get("/api/catalog/filters?hd_only=false")
        assert r_filters.status_code == 200
        fdata = r_filters.json()
        cat_names = {c["name"] for c in fdata["categories"]}
        assert {"Men", "Women", "Boys", "Girls"}.issubset(cat_names)
        assert len(fdata["colors"]) >= 5

        r_hd = client.get("/api/catalog?hd_only=true&limit=100")
        assert r_hd.status_code == 200
        hd_ids = {it["product_id"] for it in r_hd.json()["items"]}
        assert {"HDM_W01", "HDM_B01", "HDB_T01", "HDB_B01", "HDG_T01", "HDG_B01"}.issubset(hd_ids)

        r_img = client.get("/api/catalog/image/HDM_W01")
        assert r_img.status_code == 200
        assert r_img.headers["content-type"].startswith("image/")
        assert client.get("/api/catalog/image/NON_EXISTENT_ID").status_code == 404

        # 3. Select Full Outfit (Top + Bottom simultaneously) & view modes
        assert client.post("/api/session/select", json={"product_id": "HDM_W01"}).json()["top_id"] == "HDM_W01"
        r_sel_bot = client.post("/api/session/select", json={"product_id": "HDM_B01"})
        assert r_sel_bot.status_code == 200
        assert r_sel_bot.json()["top_id"] == "HDM_W01"
        assert r_sel_bot.json()["bottom_id"] == "HDM_B01"

        assert client.post("/api/session/select", json={"product_id": "NON_EXISTENT"}).status_code == 404
        assert client.post("/api/session/view", json={"view_mode": "invalid_view"}).status_code == 400

        r_view = client.post(
            "/api/session/view",
            json={"view_mode": "split", "split_ratio": 0.45, "render_mode": "fast"},
        )
        assert r_view.status_code == 200
        assert r_view.json()["view_mode"] == "split"
        assert r_view.json()["render_mode"] == "fast"

        # 4. Single frame render works cleanly in Studio Photo mode (Full Outfit!)
        r_start = client.post("/api/session/start", json={"source_mode": "kids_photo"})
        assert r_start.status_code == 200
        assert r_start.json()["mirror_running"] is True

        r_frame = client.get("/api/stream/frame")
        assert r_frame.status_code == 200
        assert r_frame.headers["content-type"] == "image/jpeg"
        assert len(r_frame.content) > 5000

        # Next / Prev stepping & voice catalog endpoint
        assert client.get("/api/voice/commands").status_code == 200
        assert client.post("/api/session/next").status_code == 200
        assert client.post("/api/session/prev").status_code == 200

        # 5. Bilingual Voice Commands (English + Arabic)
        r_v1 = client.post("/api/voice/command", json={"transcript": "next item"})
        assert r_v1.status_code == 200
        assert r_v1.json()["voice_action"]["action"] == "next"

        r_v2 = client.post("/api/voice/command", json={"transcript": "بنطلون"})
        assert r_v2.status_code == 200
        assert r_v2.json()["voice_action"]["action"] == "set_type"
        assert r_v2.json()["voice_action"]["params"]["clothing_type"] == "Bottoms"

        r_v3 = client.post("/api/voice/command", json={"transcript": "مقارنة"})
        assert r_v3.status_code == 200
        assert r_v3.json()["voice_action"]["action"] == "set_view"
        assert r_v3.json()["state"]["view_mode"] == "split"

        # 6. Lookbook Snapshot save + list + fetch + path traversal block
        r_snap = client.post("/api/session/snapshot")
        assert r_snap.status_code == 200
        snap_name = r_snap.json()["filename"]
        assert client.get(f"/api/snapshots/{snap_name}").status_code == 200
        assert client.get("/api/snapshots/..%2Fmain.py").status_code == 404

        # 7. Photo Upload endpoint works cleanly & rejects bad payloads
        assert client.post("/api/tryon/upload", files={"file": ("bad.jpg", b"notanimage", "image/jpeg")}).status_code == 400
        fake_img = np.full((320, 240, 3), 210, dtype=np.uint8)
        ok, enc = cv2.imencode(".jpg", fake_img)
        assert ok
        r_up = client.post(
            "/api/tryon/upload",
            files={"file": ("test_user.jpg", enc.tobytes(), "image/jpeg")},
        )
        assert r_up.status_code == 200
        assert r_up.json()["source_mode"] == "uploaded"

        # 8. WebSocket session sync + split + ping
        with client.websocket_connect("/ws/session") as ws:
            first = ws.receive_json()
            assert first["type"] == "state"
            ws.send_json({"type": "split", "split_ratio": 0.6})
            msg = ws.receive_json()
            assert msg["type"] in ("state", "telemetry")
            ws.send_json({"type": "ping"})
            pong = ws.receive_json()
            assert pong["type"] in ("pong", "telemetry", "state")

        # 9. Reset & Clean Stop Mirror release resources
        r_reset = client.post("/api/session/reset")
        assert r_reset.status_code == 200
        assert r_reset.json()["top_id"] is None and r_reset.json()["bottom_id"] is None

        r_stop = client.post("/api/session/stop")
        assert r_stop.status_code == 200
        assert r_stop.json()["mirror_running"] is False
