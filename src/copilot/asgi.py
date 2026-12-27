"""Production ASGI entrypoint for Gunicorn/Uvicorn."""

import asyncio
import os
import sys

import uvicorn

from copilot.db.session import ensure_windows_selector_event_loop
from copilot.main import create_app

ensure_windows_selector_event_loop()
app = create_app()


def main() -> None:
    """Run Uvicorn using SelectorEventLoop on Windows for asyncmy TLS compatibility."""
    port = int(os.getenv("PORT", "8000"))
    host = os.getenv("HOST", "0.0.0.0")
    config = uvicorn.Config(app, host=host, port=port, log_level="info")
    server = uvicorn.Server(config)
    if sys.platform == "win32":
        asyncio.run(server.serve(), loop_factory=asyncio.SelectorEventLoop)
    else:
        asyncio.run(server.serve())


if __name__ == "__main__":
    main()
