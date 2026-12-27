"""API-key authentication dependency for protected API routes."""

import secrets
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import APIKeyHeader

from copilot.config import get_settings

_api_key_scheme = APIKeyHeader(name="X-API-Key", auto_error=False)


def check_api_key(x_api_key: str | None, expected_key: str) -> str:
    """Validate an incoming X-API-Key header using constant-time comparison."""
    if not expected_key:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Server API key is not configured",
        )
    if not x_api_key or not secrets.compare_digest(x_api_key, expected_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key",
        )
    return x_api_key


async def verify_api_key(
    request: Request,
    x_api_key: Annotated[str | None, Depends(_api_key_scheme)] = None,
) -> str:
    """FastAPI dependency enforcing X-API-Key on protected endpoints (with Swagger UI Authorize support)."""
    settings = getattr(request.app.state, "settings", None) or get_settings()
    return check_api_key(x_api_key=x_api_key, expected_key=settings.app_api_key)
