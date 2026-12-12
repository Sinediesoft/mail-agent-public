"""agent 資料庫連線；Mac 使用本機位址，VPS 由環境變數指定服務位址與密碼檔。"""

from __future__ import annotations

import os

from sqlalchemy import URL
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine

from agent.core.secrets import require_secret


def database_url() -> URL:
    return URL.create(
        "postgresql+asyncpg",
        username=os.environ.get("AGENT_DB_USER", "agent"),
        password=require_secret("AGENT_DB_PASSWORD"),
        host=os.environ.get("AGENT_DB_HOST", "127.0.0.1"),
        port=int(os.environ.get("AGENT_DB_PORT", "5432")),
        database=os.environ.get("AGENT_DB_NAME", "agent"),
    )


def make_engine() -> AsyncEngine:
    return create_async_engine(database_url())


def make_sessionmaker(engine: AsyncEngine) -> async_sessionmaker:
    return async_sessionmaker(engine, expire_on_commit=False)
