"""Production ASGI entrypoint for Gunicorn/Uvicorn."""

from copilot.db.session import ensure_windows_selector_event_loop
from copilot.main import create_app

ensure_windows_selector_event_loop()
app = create_app()
