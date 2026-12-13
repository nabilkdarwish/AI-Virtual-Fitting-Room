"""FastAPI application entry point for 05_Frontend_Backend (`main.py`)."""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

try:
    from .api_routes import create_api_router
    from .application_config import DEFAULT_APP_CONFIG, AppConfig
    from .stream_service import LiveMirrorService
    from .websocket_manager import WebSocketManager
except ImportError:
    from api_routes import create_api_router
    from application_config import DEFAULT_APP_CONFIG, AppConfig
    from stream_service import LiveMirrorService
    from websocket_manager import WebSocketManager


def create_app(
    config: AppConfig = DEFAULT_APP_CONFIG,
    *,
    lazy_engine: bool = False,
    service: LiveMirrorService | None = None,
) -> FastAPI:
    """Create and configure the unified Virtual Fitting Room FastAPI application."""
    mirror_service = service or LiveMirrorService(config=config, lazy_engine=lazy_engine)
    ws_manager = WebSocketManager()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            mirror_service.close()

    app = FastAPI(
        title=config.app_title,
        version=config.app_version,
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(config.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.mirror_service = mirror_service
    app.state.ws_manager = ws_manager
    app.include_router(create_api_router(mirror_service, ws_manager))

    frontend_dir = Path(config.frontend_dir)
    src_dir = frontend_dir / "src"
    if src_dir.is_dir():
        app.mount("/src", StaticFiles(directory=str(src_dir)), name="frontend_src")

    @app.get("/", include_in_schema=False)
    async def serve_index() -> FileResponse:
        index_path = frontend_dir / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="Frontend index.html not found.")
        return FileResponse(str(index_path))

    return app


app = create_app(lazy_engine=True)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=DEFAULT_APP_CONFIG.host,
        port=DEFAULT_APP_CONFIG.port,
        reload=False,
        log_level="info",
    )
