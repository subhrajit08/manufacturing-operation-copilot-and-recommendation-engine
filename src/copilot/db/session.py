"""Async SQLAlchemy engine and session factory for MySQL 8+."""

import asyncio
import ssl
import sys
from collections.abc import AsyncIterator
from typing import Any

import certifi
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from copilot.config import Settings


def ensure_windows_selector_event_loop() -> None:
    """Use SelectorEventLoop on Windows so asyncmy TLS upgrades do not hit IOCP WinError 87."""
    if sys.platform == "win32":
        policy = asyncio.get_event_loop_policy()
        if not isinstance(policy, asyncio.WindowsSelectorEventLoopPolicy):
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def build_connect_args(settings: Settings) -> dict[str, Any]:
    """Build driver connect_args, enabling TLS SSL via certifi CA bundle when configured."""
    connect_args: dict[str, Any] = {}
    if settings.mysql_ssl and settings.database_url.startswith("mysql+"):
        ssl_ctx = ssl.create_default_context(cafile=certifi.where())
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
