"""Async SQLAlchemy engine and session factory for MySQL 8+."""

import ssl
from collections.abc import AsyncIterator
from typing import Any

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from copilot.config import Settings


def build_connect_args(settings: Settings) -> dict[str, Any]:
    """Build driver connect_args, enabling TLS SSL for managed cloud MySQL when configured."""
    connect_args: dict[str, Any] = {}
    if settings.mysql_ssl and settings.database_url.startswith("mysql+"):
        ssl_ctx = ssl.create_default_context()
        connect_args["ssl"] = ssl_ctx
    return connect_args


def create_engine_and_sessionmaker(
    settings: Settings,
) -> tuple[AsyncEngine, async_sessionmaker[AsyncSession]]:
    """Create pooled async SQLAlchemy engine and sessionmaker."""
    engine = create_async_engine(
        settings.database_url,
        pool_size=settings.mysql_pool_size,
        max_overflow=settings.mysql_max_overflow,
        pool_pre_ping=True,
        pool_recycle=1800,
        echo=False,
        connect_args=build_connect_args(settings),
    )
    session_factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )
    return engine, session_factory


async def yield_session(
    session_factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[AsyncSession]:
    """Yield an async SQLAlchemy session and close cleanly."""
    async with session_factory() as session:
        yield session
