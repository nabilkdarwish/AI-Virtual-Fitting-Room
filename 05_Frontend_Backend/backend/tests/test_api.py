import sys
from pathlib import Path

from fastapi.testclient import TestClient

FRONTEND_BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(FRONTEND_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_BACKEND_DIR))

from backend.main import app


client = TestClient(app)


def test_health_endpoint_reports_running_api():
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["catalog_items"] >= 0


def test_catalog_endpoint_and_item_lookup():
    response = client.get("/api/catalog", params={"hd_only": True})
    assert response.status_code == 200
    payload = response.json()
    assert payload["count"] >= 0
    assert "items" in payload

    if payload["items"]:
        product_id = payload["items"][0]["product_id"]
        item_response = client.get(f"/api/catalog/{product_id}")
        assert item_response.status_code == 200


def test_unknown_catalog_item_returns_404():
    response = client.get("/api/catalog/NOT-A-REAL-ID")
    assert response.status_code == 404


def test_session_lifecycle():
    create_response = client.post("/api/sessions")
    assert create_response.status_code == 200
    session = create_response.json()
    session_id = session["session_id"]

    update_response = client.patch(
        f"/api/sessions/{session_id}",
        json={"selected_garment_id": "HDM001", "display_mode": "fullscreen"},
    )
    assert update_response.status_code == 200
    updated = update_response.json()
    assert updated["selected_garment_id"] == "HDM001"
    assert updated["display_mode"] == "fullscreen"

    delete_response = client.delete(f"/api/sessions/{session_id}")
    assert delete_response.status_code == 200
    assert client.get(f"/api/sessions/{session_id}").status_code == 404


def test_voice_command_parser_endpoint():
    response = client.post("/api/voice/command", json={"text": "please try on this outfit"})
    assert response.status_code == 200
    assert response.json()["command"] == "TRY_OUTFIT"


def test_tryon_photo_requires_person_and_garment():
    missing_person = client.post("/api/tryon/photo", json={"garment_id": "HDM001"})
    assert missing_person.status_code == 400

    missing_garment = client.post(
        "/api/tryon/photo",
        json={"person_image": "not-a-valid-base64-image"},
    )
    assert missing_garment.status_code in {400, 422}


def test_display_mode_endpoint():
    response = client.patch("/api/display", json={"mode": "fullscreen"})
    assert response.status_code == 200
    assert response.json()["mode"] == "fullscreen"

    bad_response = client.patch("/api/display", json={"mode": "invalid_mode"})
    assert bad_response.status_code == 422


def test_live_tryon_endpoint_with_local_catalog():
    import base64
    import io
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), color=(220, 220, 220)).save(buffer, format="JPEG")
    person_image = base64.b64encode(buffer.getvalue()).decode("ascii")

    catalog_resp = client.get("/api/catalog", params={"hd_only": True})
    assert catalog_resp.status_code == 200
    items = catalog_resp.json().get("items", [])
    if not items:
        missing_resp = client.post(
            "/api/tryon/live",
            json={"person_image": person_image, "garment_id": "HDW001", "clothing_type": "Tops"},
        )
        assert missing_resp.status_code == 404
        return

    response = client.post(
        "/api/tryon/live",
        json={
            "person_image": person_image,
            "garment_id": items[0]["product_id"],
            "clothing_type": items[0].get("clothing_type", "Tops"),
            "mirror_flip": True,
            "fit_scale_multiplier": 1.0,
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["success"] in {True, False}
    assert "output_image" in payload