"""Comprehensive API, Recommendation, Custom Upload, Voice, and WebSocket tests for 05_Frontend_Backend."""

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
from voice_controller import VoiceCommandController  # noqa: E402


def test_voice_controller_boundaries_and_bilingual_commands() -> None:
    """Verify word-boundary matching, Arabic normalization, and recommendation/hologram actions."""
    vc = VoiceCommandController()

    # Substring collisions that used to fail must NOT misclassify
    assert vc.parse_command("try this garment").action == "unknown"
    assert vc.parse_command("small size").action == "unknown"

    # Arabic color phrase with "غير" must filter color, NOT trigger "next"
    c_ar = vc.parse_command("غير اللون للأحمر")
    assert c_ar.action == "set_color"
    assert c_ar.params["color"] == "Red"
    assert c_ar.language == "ar"

    # Arabic "غير" alone still triggers next
    assert vc.parse_command("غير").action == "next"

    # Personalized recommendation & hologram commands (EN + AR)
    r_en = vc.parse_command("recommend outfit")
    assert r_en.action == "recommend_outfit"
    assert r_en.language == "en"

    r_ar = vc.parse_command("اقترحلي طقم كامل")
    assert r_ar.action == "recommend_outfit"
    assert r_ar.language == "ar"

    h_en = vc.parse_command("hologram mode")
    assert h_en.action == "set_view"
    assert h_en.params["view_mode"] == "hologram"


def test_full_backend_rest_recommendations_uploads_and_websocket(tmp_path: Path) -> None:
    """Verify full 05_Frontend_Backend API + 04_Virtual_TryOn integration end-to-end."""
    cfg = AppConfig(
        snapshots_dir=tmp_path / "snapshots",
        custom_garments_dir=tmp_path / "custom_garments",
    )
    app = create_app(config=cfg, lazy_engine=True)

    with TestClient(app) as client:
        # 1. Health, System Info, Display Presets & HTML UI
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_sys = client.get("/api/system/info")
        assert r_sys.status_code == 200
        sys_data = r_sys.json()
        assert sys_data["catalog"]["total_items"] >= 3000
        assert sys_data["catalog"]["hd_studio_items"] >= 40

        r_presets = client.get("/api/display/presets")
        assert r_presets.status_code == 200
        preset_ids = {p["id"] for p in r_presets.json()["presets"]}
        assert {"mirror", "split", "side_by_side", "hologram"}.issubset(preset_ids)

        r_idx = client.get("/")
        assert r_idx.status_code == 200
        assert "ATELIER" in r_idx.text

        # 2. Catalog & Filters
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

        # 3. Validation errors (400/404) behave cleanly
        assert client.post("/api/session/start", json={"source_mode": "uploaded"}).status_code == 400
        assert client.post("/api/session/select", json={"top_id": "DOES_NOT_EXIST"}).status_code == 404

        # 4. Select Full Outfit & Hologram / Split views
        r_sel_top = client.post("/api/session/select", json={"product_id": "HDM_W01"})
        assert r_sel_top.status_code == 200
        assert r_sel_top.json()["top_id"] == "HDM_W01"

        r_sel_bot = client.post("/api/session/select", json={"product_id": "HDM_B01"})
        assert r_sel_bot.status_code == 200
        assert r_sel_bot.json()["top_id"] == "HDM_W01"
        assert r_sel_bot.json()["bottom_id"] == "HDM_B01"

        # Default 'ai' mode must gracefully fall back and still render a valid frame even without .pt weights
        r_default_frame = client.get("/api/stream/frame")
        assert r_default_frame.status_code == 200
        assert r_default_frame.headers["content-type"] == "image/jpeg"
        assert len(r_default_frame.content) > 5000

        # Step Next must advance past Bottoms cleanly instead of getting stuck on HDM_B01
        r_next = client.post("/api/session/next")
        assert r_next.status_code == 200
        assert r_next.json()["last_selected_id"] != "HDM_B01"

        r_view = client.post(
            "/api/session/view",
            json={"view_mode": "split", "split_ratio": 0.45, "render_mode": "fast"},
        )
        assert r_view.status_code == 200
        assert r_view.json()["view_mode"] == "split"
        assert r_view.json()["render_mode"] == "fast"

        # 5. Single frame render works cleanly in Studio Photo mode (and Hologram view)
        r_start = client.post("/api/session/start", json={"source_mode": "kids_photo"})
        assert r_start.status_code == 200
        assert r_start.json()["mirror_running"] is True

        r_frame = client.get("/api/stream/frame")
        assert r_frame.status_code == 200
        assert r_frame.headers["content-type"] == "image/jpeg"
        assert len(r_frame.content) > 5000

        r_holo = client.post("/api/session/view", json={"view_mode": "hologram"})
        assert r_holo.status_code == 200
        assert r_holo.json()["view_mode"] == "hologram"

        # 6. Personalized Fashion Recommendations (Complementary, Outfits, Similar, Apply)
        r_rec = client.get("/api/recommendations?top_id=HDM001&limit=4")
        assert r_rec.status_code == 200
        rec_data = r_rec.json()
        assert rec_data["recommended_slot"] == "bottom"
        assert len(rec_data["recommendations"]) >= 1
        assert rec_data["recommendations"][0]["compatibility_score"] > 0

        r_outfits = client.get("/api/recommendations/outfits?category=Men&limit=3")
        assert r_outfits.status_code == 200
        outfits = r_outfits.json()["outfits"]
        assert len(outfits) >= 1
        assert outfits[0]["top"]["product_id"]
        assert outfits[0]["bottom"]["product_id"]

        r_sim = client.get("/api/recommendations/similar/HDM_W01?limit=4")
        assert r_sim.status_code == 200
        assert len(r_sim.json()["similar_items"]) >= 1
        assert client.get("/api/recommendations/similar/UNKNOWN_ID").status_code == 404

        r_apply = client.post("/api/recommendations/apply", json={"category": "Men"})
        assert r_apply.status_code == 200
        assert r_apply.json()["state"]["top_id"] is not None
        assert r_apply.json()["state"]["bottom_id"] is not None

        # 7. Custom Garment Upload + Retrieval + Stateless Try-On Render
        custom_shirt = np.full((180, 140, 4), (40, 120, 210, 255), dtype=np.uint8)
        ok_g, enc_g = cv2.imencode(".png", custom_shirt)
        assert ok_g
        r_cg = client.post(
            "/api/tryon/garment-upload",
            files={"file": ("my_shirt.png", enc_g.tobytes(), "image/png")},
            data={"clothing_type": "Tops", "name": "Blue Custom Jacket"},
        )
        assert r_cg.status_code == 200
        custom_id = r_cg.json()["garment"]["product_id"]
        assert custom_id.startswith("CUSTOM_")
        assert r_cg.json()["state"]["top_id"] == custom_id
        assert client.get(f"/api/catalog/image/{custom_id}").status_code == 200
        assert any(it["product_id"] == custom_id for it in client.get("/api/catalog/custom").json()["items"])

        # Stateless single-shot render endpoint (JSON base64 + JPEG)
        sample_boy = (PROJECT_ROOT / "Dataset" / "Samples" / "sample_boy_fullbody.jpg").read_bytes()
        r_stateless = client.post(
            "/api/tryon/render",
            files={"person_file": ("boy.jpg", sample_boy, "image/jpeg")},
            data={"top_id": "HDB_T01", "bottom_id": "HDB_B01", "render_mode": "fast", "response_format": "json"},
        )
        assert r_stateless.status_code == 200
        st_json = r_stateless.json()
        assert len(st_json["image_base64"]) > 1000
        assert st_json["metadata"]["active_garment_ids"] == ["HDB_T01", "HDB_B01"]

        # 8. Bilingual Voice Commands (English + Arabic + Recommend)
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

        r_v4 = client.post("/api/voice/command", json={"transcript": "اقترحلي طقم"})
        assert r_v4.status_code == 200
        assert r_v4.json()["voice_action"]["action"] == "recommend_outfit"
        assert r_v4.json()["recommendation"] is not None

        # 9. Lookbook Snapshot save + list + fetch + delete + path traversal block
        r_snap = client.post("/api/session/snapshot")
        assert r_snap.status_code == 200
        snap_name = r_snap.json()["filename"]
        assert client.get(f"/api/snapshots/{snap_name}").status_code == 200
        assert client.get("/api/snapshots/..%2Fmain.py").status_code == 404
        assert client.delete(f"/api/snapshots/{snap_name}").status_code == 200
        assert client.get(f"/api/snapshots/{snap_name}").status_code == 404

        # 10. Photo Upload endpoint works cleanly
        fake_img = np.full((320, 240, 3), 210, dtype=np.uint8)
        ok, enc = cv2.imencode(".jpg", fake_img)
        assert ok
        r_up = client.post(
            "/api/tryon/upload",
            files={"file": ("test_user.jpg", enc.tobytes(), "image/jpeg")},
        )
        assert r_up.status_code == 200
        assert r_up.json()["source_mode"] == "uploaded"

        # 11. WebSocket session sync + ping
        with client.websocket_connect("/ws/session") as ws:
            first = ws.receive_json()
            assert first["type"] == "state"
            ws.send_json({"type": "ping"})
            pong = ws.receive_json()
            assert pong["type"] in ("pong", "telemetry")

        # 12. Clean Stop Mirror releases resources
        r_stop = client.post("/api/session/stop")
        assert r_stop.status_code == 200
        assert r_stop.json()["mirror_running"] is False
