"""
Single-click Python launcher for the AI Virtual Fitting Room.

Run directly from VS Code / PyCharm (▶ button) or terminal:
    python run.py                 # Launches the Streamlit Virtual Fitting Room UI in browser
    python run.py --webcam        # Runs pure-OpenCV live laptop mirror window (press 'q' to quit)
    python run.py --photo p.jpg --garment g.jpg --out result.png   # Single-photo CLI try-on
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
APP_PATH = PROJECT_ROOT / "05_Frontend_Backend" / "frontend" / "app.py"
TRYON_DIR = PROJECT_ROOT / "04_Virtual_TryOn"


def _find_python_with_streamlit() -> str:
    """Prefer current interpreter if streamlit is installed, else fall back to conda 'ai' env."""
    try:
        import streamlit  # noqa: F401

        return sys.executable
    except ImportError:
        candidates = [
            Path.home() / "miniconda3" / "envs" / "ai" / "bin" / "python",
            Path.home() / "anaconda3" / "envs" / "ai" / "bin" / "python",
        ]
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)
        return sys.executable


def launch_streamlit(port: int = 8501) -> int:
    py = _find_python_with_streamlit()
    cmd = [
        py,
        "-m",
        "streamlit",
        "run",
        str(APP_PATH),
        "--server.port",
        str(port),
    ]
    print(f"[AI Virtual Fitting Room] Starting Streamlit UI with {py} ...")
    return subprocess.call(cmd, cwd=str(PROJECT_ROOT))


def launch_backend(host: str = "127.0.0.1", port: int = 8000) -> subprocess.Popen:
    py = _find_python_with_streamlit()
    cmd = [
        py,
        "-m",
        "uvicorn",
        "backend.main:app",
        "--host",
        host,
        "--port",
        str(port),
    ]
    print(f"[AI Virtual Fitting Room] Starting FastAPI backend with {py} ...")
    backend_dir = PROJECT_ROOT / "05_Frontend_Backend"
    return subprocess.Popen(cmd, cwd=str(backend_dir))


def launch_project(streamlit_port: int = 8501, backend_port: int = 8000) -> int:
    backend = launch_backend(port=backend_port)
    try:
        health_url = f"http://127.0.0.1:{backend_port}/health"
        for _ in range(40):
            if backend.poll() is not None:
                return backend.returncode or 1
            try:
                with urllib.request.urlopen(health_url, timeout=0.5) as response:
                    if response.status == 200:
                        break
            except Exception:
                time.sleep(0.25)
        return launch_streamlit(port=streamlit_port)
    finally:
        if backend.poll() is None:
            backend.terminate()
            try:
                backend.wait(timeout=5)
            except subprocess.TimeoutExpired:
                backend.kill()


def run_opencv_webcam(garment_path: str | None = None, camera_index: int = 0) -> int:
    """Pure Python / OpenCV live laptop mirror window (no browser required)."""
    import cv2

    if str(TRYON_DIR) not in sys.path:
        sys.path.insert(0, str(TRYON_DIR))
    from tryon_config import TryOnConfig
    from tryon_engine import TryOnEngine

    if garment_path is None:
        catalog_tops = sorted((PROJECT_ROOT / "Dataset" / "Catalog" / "Men" / "Tops").glob("*.jpg"))
        if not catalog_tops:
            raise FileNotFoundError(
                "No garment specified and no default images found in Dataset/Catalog/Men/Tops/. "
                "Pass --garment path/to/shirt.jpg"
            )
        garment_path = str(catalog_tops[0])

    cfg = TryOnConfig(warping_method="tps", segmentation_method="mediapipe_binary")
    engine = TryOnEngine(config=cfg)
    prepared = engine.garment_loader.load(garment_path, clothing_type="Tops")
    print(f"[Live Mirror] Garment: {garment_path} | Press 'q' to quit.")
    try:
        with engine.open_laptop_camera(camera_index=camera_index) as cam:
            while True:
                ok, frame_bgr = cam.read_frame()
                if not ok or frame_bgr is None:
                    if cam.should_abort_on_failures():
                        print("[Live Mirror] Camera disconnected.")
                        break
                    continue
                res = engine.process_bgr_frame(
                    frame_bgr=frame_bgr,
                    garment=prepared,
                    is_live_video=True,
                )
                vis_bgr = cv2.cvtColor(res.final_frame, cv2.COLOR_RGB2BGR)
                cv2.putText(
                    vis_bgr,
                    f"FPS: {res.fps:.1f} | {res.mode_used} | Press Q to quit",
                    (16, 34),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (56, 189, 248),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow("AI Virtual Fitting Room - Live Mirror", vis_bgr)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
    finally:
        engine.close()
        cv2.destroyAllWindows()
    return 0


def run_single_photo(photo_path: str, garment_path: str, out_path: str, mode: str) -> int:
    """Run the complete pipeline on one photo + garment directly from Python."""
    from PIL import Image

    if str(TRYON_DIR) not in sys.path:
        sys.path.insert(0, str(TRYON_DIR))
    from tryon_config import TryOnConfig
    from tryon_engine import TryOnEngine

    engine = TryOnEngine(config=TryOnConfig(engine_mode=mode))
    try:
        res = engine.process_frame(
            frame=Image.open(photo_path),
            garment=garment_path,
            mode=mode,
        )
        Image.fromarray(res.final_frame).save(out_path)
        print(f"[Done] {res.status_message}")
        print(f"[Saved] {os.path.abspath(out_path)}")
        return 0 if res.success else 1
    finally:
        engine.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="AI Virtual Fitting Room Launcher")
    parser.add_argument("--webcam", action="store_true", help="Launch OpenCV live mirror window")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--photo", type=str, default=None, help="Input person photo path")
    parser.add_argument("--garment", type=str, default=None, help="Garment image path")
    parser.add_argument("--out", type=str, default="tryon_output.png", help="Output image path")
    parser.add_argument(
        "--mode",
        choices=("fast_warp", "ai_enhanced"),
        default="fast_warp",
        help="Try-on engine mode",
    )
    parser.add_argument("--port", type=int, default=8501, help="Streamlit server port")
    parser.add_argument("--backend-port", type=int, default=8000, help="FastAPI server port")
    parser.add_argument("--backend-only", action="store_true", help="Launch only the FastAPI backend")
    args = parser.parse_args()

    if args.photo and args.garment:
        return run_single_photo(args.photo, args.garment, args.out, args.mode)
    if args.webcam:
        return run_opencv_webcam(garment_path=args.garment, camera_index=args.camera)
    if args.backend_only:
        backend = launch_backend(port=args.backend_port)
        try:
            return backend.wait()
        except KeyboardInterrupt:
            if backend.poll() is None:
                backend.terminate()
                backend.wait(timeout=5)
            return 0
    return launch_project(streamlit_port=args.port, backend_port=args.backend_port)


if __name__ == "__main__":
    raise SystemExit(main())
