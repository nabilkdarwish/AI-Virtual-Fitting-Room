"""One-click unified launcher for the AI Virtual Fitting Room (`run.py`).

Run directly from VS Code / PyCharm (▶ button) or terminal:
    python run.py                     # Start FastAPI backend + Web Studio (http://127.0.0.1:8000)
    python run.py --docs              # Start FastAPI backend & open Swagger API Docs (/docs) for testing
    python run.py --no-browser        # Start backend server without opening a browser tab
    python run.py --check             # Run backend & pipeline diagnostics + smoke test without starting server
    python run.py --webcam            # Launch standalone OpenCV live laptop mirror window (press Q to quit)
    python run.py --photo person.jpg --garment shirt.jpg --out result.png   # Single-photo CLI try-on
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
VENV_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
BACKEND_DIR = PROJECT_ROOT / "05_Frontend_Backend" / "backend"


def _ensure_venv_python() -> None:
    """Re-exec seamlessly using project .venv Python when launched from a bare system interpreter."""
    if os.environ.get("VFR_REEXEC_DONE") == "1":
        return
    try:
        import cv2  # noqa: F401
        import fastapi  # noqa: F401
        import mediapipe  # noqa: F401
        return
    except ImportError:
        pass

    if VENV_PYTHON.is_file() and Path(sys.executable).resolve() != VENV_PYTHON.resolve():
        env = os.environ.copy()
        env["VFR_REEXEC_DONE"] = "1"
        raise SystemExit(subprocess.call([str(VENV_PYTHON), str(__file__), *sys.argv[1:]], env=env))


def _prepare_paths() -> None:
    for p in (
        PROJECT_ROOT,
        BACKEND_DIR,
        PROJECT_ROOT / "01_Computer_Vision",
        PROJECT_ROOT / "03_AI_Models",
        PROJECT_ROOT / "04_Virtual_TryOn",
    ):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def _open_browser_when_ready(url: str) -> None:
    time.sleep(1.4)
    try:
        webbrowser.open(url)
    except Exception:
        pass


def run_backend_check() -> int:
    """Verify dependencies, catalog, pretrained models, FastAPI routes, and sample frame render."""
    _prepare_paths()
    from fastapi.testclient import TestClient

    from application_config import DEFAULT_APP_CONFIG
    from main import create_app

    print("[Check] Initializing FastAPI backend + VirtualTryOnEngine ...")
    app = create_app(config=DEFAULT_APP_CONFIG, lazy_engine=False)
    with TestClient(app) as client:
        info = client.get("/api/system/info").json()
        print("[System Info]")
        print(json.dumps(info, indent=2))

        r_health = client.get("/api/health")
        assert r_health.status_code == 200, f"Health check failed: {r_health.text}"

        r_rec = client.get("/api/recommendations/outfits?limit=2")
        assert r_rec.status_code == 200, f"Recommendations failed: {r_rec.text}"
        outfits = r_rec.json().get("outfits", [])
        print(f"[Recommendations] Top outfit count: {len(outfits)}")
        if outfits:
            print(f"  #1: {outfits[0]['title']} (score={outfits[0]['compatibility_score']}%, {outfits[0]['harmony_tag']})")

        r_frame = client.get("/api/stream/frame")
        assert r_frame.status_code == 200 and len(r_frame.content) > 5000, "Sample frame render failed"
        print(f"[Render Smoke Test] OK ({len(r_frame.content)} bytes JPEG)")
    print("[Check] ALL BACKEND CHECKS PASSED.")
    return 0


def run_opencv_webcam(garment_id: str | None = None, camera_index: int = 0) -> int:
    """Launch standalone OpenCV live laptop mirror window via 04_Virtual_TryOn."""
    import cv2

    _prepare_paths()
    from camera_manager import CameraManager
    from tryon_engine import VirtualTryOnEngine
    from vision_config import VisionConfig

    gid = garment_id or "HDM_W01"
    print(f"[OpenCV Mirror] Starting webcam index={camera_index} with garment={gid}. Press Q or ESC to quit.")
    with VirtualTryOnEngine(device="auto") as engine, CameraManager(
        config=VisionConfig(camera_index=camera_index, frame_width=640, frame_height=480)
    ) as cam:
        engine.select_garment(gid)
        while True:
            ok, frame_bgr = cam.read_frame()
            if not ok or frame_bgr is None:
                if cam.should_abort_on_failures():
                    print("[OpenCV Mirror] Camera disconnected.")
                    break
                continue
            out = engine.process_frame(frame_bgr, live_mode=True, view_mode="mirror")
            vis = out.output_bgr.copy()
            cv2.putText(
                vis,
                f"FPS {out.live_fps:.1f} | {out.active_mode} | Press Q to quit",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (120, 245, 195),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("AI Virtual Fitting Room - Live Mirror", vis)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q"), 27):
                break
    cv2.destroyAllWindows()
    return 0


def run_single_photo(
    photo_path: str,
    garment: str,
    out_path: str,
    *,
    bottom: str | None = None,
    use_ai: bool = True,
    view_mode: str = "mirror",
) -> int:
    """Run the full 4-module try-on pipeline on one image from the command line."""
    import cv2

    _prepare_paths()
    from tryon_engine import VirtualTryOnEngine

    img = cv2.imread(photo_path)
    if img is None:
        raise FileNotFoundError(f"Person photo not found or unreadable: {photo_path}")

    with VirtualTryOnEngine(device="auto") as engine:
        if bottom:
            out = engine.process_frame(
                img,
                top_id=garment,
                bottom_id=bottom,
                live_mode=False,
                use_ai=use_ai,
                view_mode=view_mode,
            )
        else:
            out = engine.process_frame(
                img,
                garment_id=garment,
                live_mode=False,
                use_ai=use_ai,
                view_mode=view_mode,
            )
        cv2.imwrite(out_path, out.output_bgr)
        print(
            f"[Done] Saved -> {os.path.abspath(out_path)} "
            f"(mode={out.active_mode}, device={out.device_used}, latency={out.total_latency_ms:.1f} ms)"
        )
    return 0


def run_server(
    *,
    host: str,
    port: int,
    open_docs: bool = False,
    no_browser: bool = False,
    lazy: bool = False,
) -> int:
    """Start the unified FastAPI Virtual Fitting Room backend server."""
    import uvicorn

    _prepare_paths()
    from application_config import AppConfig
    from main import create_app

    cfg = AppConfig(host=host, port=port)
    base_url = f"http://{cfg.host}:{cfg.port}"
    target_url = f"{base_url}/docs" if open_docs else base_url

    print("=" * 68)
    print("  AI-Powered Real-Time Virtual Fitting Room")
    print(f"  Swagger API Docs (Test Backend) : {base_url}/docs")
    print(f"  ReDoc API Reference             : {base_url}/redoc")
    print(f"  Studio Web UI                   : {base_url}")
    print(f"  Live MJPEG Stream               : {base_url}/api/stream/video")
    print("  Press Ctrl+C to stop cleanly and release webcam/GPU.")
    print("=" * 68)

    if not no_browser and os.environ.get("VFR_NO_BROWSER", "0") != "1":
        threading.Thread(target=_open_browser_when_ready, args=(target_url,), daemon=True).start()

    application = create_app(config=cfg, lazy_engine=lazy)
    uvicorn.run(application, host=cfg.host, port=cfg.port, log_level="info")
    return 0


def main() -> int:
    _ensure_venv_python()
    parser = argparse.ArgumentParser(description="AI Virtual Fitting Room Launcher")
    parser.add_argument("--host", default=os.environ.get("VFR_HOST", "127.0.0.1"), help="Backend bind host")
    parser.add_argument("--port", type=int, default=int(os.environ.get("VFR_PORT", "8000")), help="Backend bind port")
    parser.add_argument("--docs", action="store_true", help="Open Swagger API Docs (/docs) directly for backend testing")
    parser.add_argument("--no-browser", action="store_true", help="Start server without launching browser")
    parser.add_argument("--lazy", action="store_true", help="Lazy-initialize engine on first API request")
    parser.add_argument("--check", action="store_true", help="Run automated backend & pipeline verification checks")
    parser.add_argument("--webcam", action="store_true", help="Launch OpenCV live webcam mirror (no browser)")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index for --webcam mode (default: 0)")
    parser.add_argument("--photo", type=str, default=None, help="Person photo path for CLI single-image try-on")
    parser.add_argument("--garment", type=str, default="HDM_W01", help="Garment product_id or path")
    parser.add_argument("--bottom", type=str, default=None, help="Optional bottom garment_id/path for full outfit CLI")
    parser.add_argument("--out", type=str, default="tryon_output.png", help="Output path for --photo mode")
    parser.add_argument("--fast", action="store_true", help="Use fast geometric rendering in --photo mode")
    parser.add_argument(
        "--view",
        choices=("mirror", "split", "side_by_side", "hologram"),
        default="mirror",
        help="Display view mode for --photo",
    )
    args = parser.parse_args()

    if args.check:
        return run_backend_check()
    if args.photo:
        return run_single_photo(
            args.photo,
            args.garment,
            args.out,
            bottom=args.bottom,
            use_ai=not args.fast,
            view_mode=args.view,
        )
    if args.webcam:
        return run_opencv_webcam(garment_id=args.garment, camera_index=args.camera)

    return run_server(
        host=args.host,
        port=args.port,
        open_docs=args.docs,
        no_browser=args.no_browser,
        lazy=args.lazy,
    )


if __name__ == "__main__":
    raise SystemExit(main())
