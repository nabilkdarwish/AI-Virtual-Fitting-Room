"""FastAPI application entry point for the virtual fitting-room backend."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

try:
    from .api_routes import create_router
    from .application_config import settings
    from .session_manager import SessionManager
    from .websocket_manager import WebSocketManager
except ImportError:
    from api_routes import create_router
    from application_config import settings
    from session_manager import SessionManager
    from websocket_manager import WebSocketManager


def create_app() -> FastAPI:
    app = FastAPI(
        title="AI Virtual Fitting Room API",
        version="1.0.0",
        debug=settings.debug_mode,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:8501", "http://localhost:8501"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    sessions = SessionManager()
    websocket_manager = WebSocketManager()
    app.state.sessions = sessions
    app.state.websocket_manager = websocket_manager
    app.include_router(create_router(sessions, websocket_manager))
    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=settings.backend_host,
        port=settings.backend_port,
        reload=settings.debug_mode,
    )