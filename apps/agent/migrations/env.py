"""Alembic：連線設定與應用程式共用 agent.db.engine（密碼來自環境變數，不寫進 alembic.ini）。

執行：./infra/agent.sh alembic upgrade head
"""

import asyncio
from logging.config import fileConfig

from alembic import context
from sqlalchemy.engine import Connection

from agent.db.engine import make_engine
from agent.db.tables import Base

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)


def do_run_migrations(connection: Connection) -> None:
    context.configure(connection=connection, target_metadata=Base.metadata, compare_type=True)
    with context.begin_transaction():
        context.run_migrations()


async def run_migrations() -> None:
    engine = make_engine()
    async with engine.connect() as connection:
        await connection.run_sync(do_run_migrations)
    await engine.dispose()


if context.is_offline_mode():
    raise SystemExit("不支援離線模式，請直接連資料庫執行")
asyncio.run(run_migrations())
