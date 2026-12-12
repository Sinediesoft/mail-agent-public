"""把權限閘的每次工具呼叫寫進 tool_calls。"""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from agent.core.gate import Recorder, ToolCallRecord
from agent.db.tables import ToolCall


def db_recorder(sessionmaker: async_sessionmaker[AsyncSession]) -> Recorder:
    async def record(r: ToolCallRecord) -> None:
        async with sessionmaker.begin() as session:
            session.add(ToolCall(
                run_id=r.run_id, purpose=r.purpose, tool=r.tool, level=r.level.value if r.level else None,
                arguments=dict(r.arguments), status=r.status, error=r.error,
                result_chars=r.result_chars, latency_ms=r.latency_ms,
            ))

    return record
