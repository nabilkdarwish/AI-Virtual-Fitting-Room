import sys
from pathlib import Path

import pytest

FRONTEND_BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(FRONTEND_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_BACKEND_DIR))

from backend.application_config import ApplicationConfig
from backend.display_controller import DisplayController
from backend.session_manager import SessionManager
from backend.voice_controller import VoiceController


def test_application_config_defaults_from_environment(monkeypatch):
    monkeypatch.setenv("BACKEND_PORT", "9001")
    monkeypatch.setenv("CAMERA_MIRROR_MODE", "false")
    config = ApplicationConfig.from_env()
    assert config.backend_port == 9001
    assert config.camera_mirror_mode is False


def test_session_manager_selects_garment():
    sessions = SessionManager()
    session = sessions.create()
    updated = sessions.update(session["session_id"], selected_garment_id="HDM001")
    assert updated is not None
    assert updated["selected_garment_id"] == "HDM001"


def test_voice_controller_recognizes_supported_commands():
    voice = VoiceController(enabled=True)
    assert voice.parse_command("Next garment")["command"] == "NEXT"
    assert voice.parse_command("change color")["command"] == "CHANGE_COLOR"
    assert voice.parse_command("unknown phrase")["command"] == "UNKNOWN"


def test_display_controller_rejects_unknown_mode():
    display = DisplayController(fullscreen=False)
    with pytest.raises(ValueError):
        display.set_mode("unknown")
