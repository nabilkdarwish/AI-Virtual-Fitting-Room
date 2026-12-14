# 05_Frontend_Backend

FastAPI backend, MJPEG real-time mirror streaming, WebSocket telemetry, English/Arabic voice controller, session manager, and web frontend for the AI Virtual Fitting Room.

## Architecture
- **Backend:** `FastAPI`, `Uvicorn`, `WebSockets`, `Pydantic`, and `OpenCV` streaming processed frames from `04_Virtual_TryOn.VirtualTryOnEngine`.
- **Frontend:** Vanilla HTML/CSS/JS studio interface (`frontend/index.html`, `frontend/src/app.js`, `frontend/src/services/api.js`, `frontend/src/services/voice.js`) with live mirror stream, static studio photo selection, custom photo upload, outfit stacking (`Top + Bottom` or `Dresses`), catalog filtering (category, type, color, search), display modes (`Mirror`, `Split`, `Side-by-Side`, Fullscreen), and voice control.
- **Voice Control:** Supports both English and Egyptian Arabic voice commands (`next`, `pants`, `boys`, `split`, `snapshot`, `بنطلون`, `مقارنة`, `صور`).

## File Layout

### Frontend (`frontend/`)
- `index.html`: Studio UI layout, catalog sidebar, active outfit controls, and viewport modes.
- `src/app.js`: Frontend state management, catalog rendering, and WebSocket listener.
- `src/services/api.js`: REST client wrapper for catalog, session, snapshot, and photo upload endpoints.
- `src/services/voice.js`: Web Speech API hook forwarding transcripts to `/api/voice/command`.
- `src/styles/app.css`: Responsive UI styling.

### Backend (`backend/`)
- `application_config.py`: Server host/port, camera defaults, catalog/sample directories, and lookbook snapshot path.
- `session_manager.py`: Thread-safe active session state (`top_id`, `bottom_id`, view mode, input source, catalog filters).
- `display_controller.py`: View mode switching and high-resolution lookbook snapshot saving.
- `voice_controller.py`: Bilingual intent matching (English and Arabic) mapped to studio actions.
- `websocket_manager.py`: Live broadcast manager for session updates and FPS/Latency/VRAM telemetry.
- `stream_service.py`: Background webcam capture/inference loop and static-frame caching tied to `VirtualTryOnEngine`.
- `api_routes.py` & `main.py`: FastAPI REST endpoints, `/api/stream` MJPEG feed, and `/ws` socket endpoint.

## Running & Tests
Launch from root (`python main.py`) or module launcher (`python 05_Frontend_Backend/run_app.py`) to open `http://127.0.0.1:8000`.

```bash
pytest 05_Frontend_Backend/backend/tests -v
```
