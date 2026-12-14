"""Unified entry point for the AI Virtual Fitting Room web application."""

from __future__ import annotations

import argparse
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parent
BACKEND_DIR = PROJECT_ROOT / "05_Frontend_Backend" / "backend"
for path_entry in (PROJECT_ROOT, BACKEND_DIR):
    path_str = str(path_entry)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from application_config import DEFAULT_APP_CONFIG  # noqa: E402
from main import create_app  # noqa: E402


def _open_browser_when_ready(host: str, port: int) -> None:
    """Poll local health endpoint briefly, then open the default web browser."""
    connect_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    url = f"http://{connect_host}:{port}"
    health_url = f"{url}/api/health"
    for _ in range(30):
        time.sleep(0.25)
        try:
            with urllib.request.urlopen(health_url, timeout=0.6) as resp:
                if resp.status == 200:
                    break
        except Exception:
            continue
    try:
        webbrowser.open(url)
    except Exception:
        pass


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the AI Virtual Fitting Room server.")
    parser.add_argument("--host", default=DEFAULT_APP_CONFIG.host, help="Bind host address")
    parser.add_argument("--port", type=int, default=DEFAULT_APP_CONFIG.port, help="Bind TCP port")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate application initialization and exit cleanly without starting uvicorn",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = DEFAULT_APP_CONFIG
    if args.host != config.host or args.port != config.port:
        from dataclasses import replace

        config = replace(config, host=args.host, port=args.port)

    application = create_app(config=config, lazy_engine=False)
    if args.check:
        svc = getattr(application.state, "service", None)
        print("Virtual Fitting Room preflight check passed.")
        if svc is not None:
            svc.shutdown()
        return

    display_host = "127.0.0.1" if args.host in ("0.0.0.0", "::", "") else args.host
    print(f"AI Virtual Fitting Room running at http://{display_host}:{args.port}")
    print("Press Ctrl+C to stop.")

    if not args.no_browser:
        threading.Thread(
            target=_open_browser_when_ready,
            args=(args.host, args.port),
            daemon=True,
        ).start()

    uvicorn.run(application, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
