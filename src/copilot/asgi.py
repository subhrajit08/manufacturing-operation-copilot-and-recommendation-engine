"""Production ASGI entrypoint for Gunicorn/Uvicorn."""

from copilot.main import create_app

app = create_app()
