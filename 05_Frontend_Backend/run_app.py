"""One-click launcher for the AI Virtual Fitting Room web application (05_Frontend_Backend).

Open this file in VS Code and click the Run (▶) button, or run from terminal:
    python 05_Frontend_Backend/run_app.py            # Starts server & opens studio
    python 05_Frontend_Backend/run_app.py --docs     # Starts server & opens Swagger API /docs
    python 05_Frontend_Backend/run_app.py --no-browser
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
BACKEND_DIR = MODULE_DIR / "backend"
PROJECT_ROOT = MODULE_DIR.parent
VENV_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"


def _ensure_venv_python() -> None:
    if os.environ.get("VFR_REEXEC_DONE") == "1":
        return
    try:
        import cv2  # noqa: F401
        import fastapi  # noqa: F401
        import mediapipe  # noqa: F401
        import uvicorn  # noqa: F401
        return
    except ImportError:
        pass
    if VENV_PYTHON.is_file() and Path(sys.executable).resolve() != VENV_PYTHON.resolve():
        env = os.environ.copy()
        env["VFR_REEXEC_DONE"] = "1"
        raise SystemExit(subprocess.call([str(VENV_PYTHON), str(__file__), *sys.argv[1:]], env=env))


_ensure_venv_python()

import uvicorn  # noqa: E402

for p in (PROJECT_ROOT, BACKEND_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from application_config import DEFAULT_APP_CONFIG, AppConfig  # noqa: E402
from main import create_app  # noqa: E402


def _open_browser_when_ready(url: str) -> None:
    time.sleep(1.4)
    try:
        webbrowser.open(url)
    except Exception:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="05_Frontend_Backend FastAPI Studio & API Launcher")
    parser.add_argument("--host", default=DEFAULT_APP_CONFIG.host, help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=DEFAULT_APP_CONFIG.port, help="Bind port (default: 8000)")
    parser.add_argument("--docs", action="store_true", help="Open Swagger UI (/docs) in browser instead of studio root")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    parser.add_argument("--lazy", action="store_true", help="Lazy-load VirtualTryOnEngine on first request")
    args = parser.parse_args()

    cfg = AppConfig(host=args.host, port=args.port)
    base_url = f"http://{cfg.host}:{cfg.port}"
    target_url = f"{base_url}/docs" if args.docs else base_url

    print("=" * 68)
    print("  AI-Powered Real-Time Virtual Fitting Room — Backend & Studio")
    print(f"  Swagger API Docs (Test Backend) : {base_url}/docs")
    print(f"  ReDoc API Reference             : {base_url}/redoc")
    print(f"  Studio Web UI                   : {base_url}")
    print(f"  Live MJPEG Stream               : {base_url}/api/stream/video")
    print("  Press Ctrl+C to stop cleanly and release webcam/GPU.")
    print("=" * 68)

    if not args.no_browser and os.environ.get("VFR_NO_BROWSER", "0") != "1":
        threading.Thread(target=_open_browser_when_ready, args=(target_url,), daemon=True).start()

    application = create_app(config=cfg, lazy_engine=args.lazy)
    uvicorn.run(application, host=cfg.host, port=cfg.port, log_level="info")


if __name__ == "__main__":
    main()
