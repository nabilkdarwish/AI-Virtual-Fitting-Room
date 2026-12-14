"""One-click launcher for the complete AI Virtual Fitting Room web application (05_Frontend_Backend).

Open this file in VS Code and click the Run (▶) button:
- Starts the FastAPI + VirtualTryOnEngine backend on http://127.0.0.1:8000
- Opens the Virtual Fitting Room Studio automatically in your default browser
- Releases the laptop webcam and GPU VRAM cleanly when stopped (Ctrl+C)
"""

from __future__ import annotations

import sys
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn

MODULE_DIR = Path(__file__).resolve().parent
BACKEND_DIR = MODULE_DIR / "backend"
PROJECT_ROOT = MODULE_DIR.parent
for p in (PROJECT_ROOT, BACKEND_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from application_config import DEFAULT_APP_CONFIG  # noqa: E402
from main import create_app  # noqa: E402


def _open_browser_when_ready(url: str) -> None:
    time.sleep(1.4)
    try:
        webbrowser.open(url)
    except Exception:
        pass


def main() -> None:
    host = DEFAULT_APP_CONFIG.host
    port = DEFAULT_APP_CONFIG.port
    url = f"http://{host}:{port}"

    print("=" * 64)
    print("  AI-Powered Real-Time Virtual Fitting Room")
    print(f"  Studio Mirror URL : {url}")
    print("  Press Ctrl+C to stop cleanly and release webcam/GPU.")
    print("=" * 64)

    if "--no-browser" not in sys.argv:
        threading.Thread(target=_open_browser_when_ready, args=(url,), daemon=True).start()

    application = create_app(config=DEFAULT_APP_CONFIG, lazy_engine=False)
    uvicorn.run(application, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
