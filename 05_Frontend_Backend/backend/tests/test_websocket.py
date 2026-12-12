import sys
from pathlib import Path

from fastapi.testclient import TestClient

FRONTEND_BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(FRONTEND_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_BACKEND_DIR))

from backend.main import app


def test_websocket_connect_and_receive_event():
    client = TestClient(app)
    with client.websocket_connect("/ws") as websocket:
        connected = websocket.receive_json()
        assert connected == {"type": "connected", "status": "ok"}

        websocket.send_json({"action": "next"})
        event = websocket.receive_json()
        assert event["type"] == "event"
        assert event["payload"]["action"] == "next"