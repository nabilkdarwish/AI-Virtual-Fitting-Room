"""Comprehensive API, WebSocket, Voice, and Session tests for 05_Frontend_Backend."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parents[1]
for p in (PROJECT_ROOT, BACKEND_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from application_config import AppConfig  # noqa: E402
from main import create_app  # noqa: E402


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
        hd_items = r_hd.json()["items"]
        hd_ids = {it["product_id"] for it in hd_items}
        assert {"HDM_W01", "HDM_B01", "HDB_T01", "HDB_B01", "HDG_T01", "HDG_B01"}.issubset(hd_ids)

        # Garment image serving works
        r_img = client.get("/api/catalog/image/HDM_W01")
        assert r_img.status_code == 200
        assert r_img.headers["content-type"].startswith("image/")

        # 3. Select Full Outfit (Top + Bottom simultaneously) & update view modes
        r_sel_top = client.post("/api/session/select", json={"product_id": "HDM_W01"})
        assert r_sel_top.status_code == 200
        assert r_sel_top.json()["top_id"] == "HDM_W01"

        r_sel_bot = client.post("/api/session/select", json={"product_id": "HDM_B01"})
        assert r_sel_bot.status_code == 200
        assert r_sel_bot.json()["top_id"] == "HDM_W01"
        assert r_sel_bot.json()["bottom_id"] == "HDM_B01"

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

        # 7. Photo Upload endpoint works cleanly
        fake_img = np.full((320, 240, 3), 210, dtype=np.uint8)
        ok, enc = cv2.imencode(".jpg", fake_img)
        assert ok
        r_up = client.post(
            "/api/tryon/upload",
            files={"file": ("test_user.jpg", enc.tobytes(), "image/jpeg")},
        )
        assert r_up.status_code == 200
        assert r_up.json()["source_mode"] == "uploaded"

        # 8. WebSocket session sync + ping
        with client.websocket_connect("/ws/session") as ws:
            first = ws.receive_json()
            assert first["type"] == "state"
            ws.send_json({"type": "ping"})
            pong = ws.receive_json()
            assert pong["type"] in ("pong", "telemetry")

        # 9. Clean Stop Mirror releases resources
        r_stop = client.post("/api/session/stop")
        assert r_stop.status_code == 200
        assert r_stop.json()["mirror_running"] is False
