"""用量紀錄（企劃書 §08、決策 #22）：每次模型呼叫寫一筆 usage_log，費用在寫入時算好。

Agent 一律透過 UsageMeter 呼叫 Adapter，不直接呼叫，才不會漏記。
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Callable, Mapping
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, Literal

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from agent.db.tables import UsageLog
from agent.providers.base import Adapter, ProviderError
from agent.providers.catalog import CATALOG_BY_MODEL, CatalogEntry
from agent.providers.messages import ModelResponse, StreamDone, StreamEvent, Usage

# 判讀、對話、擬稿、每日摘要、大型任務規劃、評估、開發測試（企劃書 §08 模式用途）
Purpose = Literal["triage", "chat", "draft", "digest", "planning", "memory", "eval", "dev"]
_MTOK = Decimal(1_000_000)


def cost_usd(
    provider: str,
    model: str,
    usage: Usage,
    at: datetime,
    catalog: Mapping[tuple[str, str], CatalogEntry] = CATALOG_BY_MODEL,
) -> Decimal | None:
    """這次呼叫的費用；本地模型和走訂閱的 Hermes 是 0，目錄裡沒有價格的雲端模型回 None（未知）。"""
    if provider in ("ollama", "hermes"):
        return Decimal(0)
    entry = catalog.get((provider, model))
    if entry is None:
        return None
    prompt = usage.input_tokens + usage.cache_read_tokens + usage.cache_write_tokens
    # 生效日期用 UTC 日期判斷，跨日前後幾小時的誤差可以接受
    price = entry.price_for(prompt, at.astimezone(UTC).date())
    total = (
        usage.input_tokens * price.input
        + usage.output_tokens * price.output
        + usage.cache_read_tokens * price.cache_read
        + usage.cache_write_tokens * price.cache_write
    )
    return (total / _MTOK).quantize(Decimal("0.000001"))


class UsageMeter:
    """包住 Adapter 的 complete／stream：量延遲、算費用、寫 usage_log。失敗的呼叫也記，然後照樣丟出錯誤。"""

    def __init__(
        self,
        sessionmaker: async_sessionmaker[AsyncSession],
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._sessionmaker = sessionmaker
        self._now = now

    async def complete(self, adapter: Adapter, *, purpose: Purpose, model: str, **kwargs: Any) -> ModelResponse:
        start = time.monotonic()
        try:
            response = await adapter.complete(model=model, **kwargs)
        except ProviderError as exc:
            await self._record(adapter.provider, model, purpose, False, start, error=exc)
            raise
        await self._record(adapter.provider, model, purpose, False, start, response=response)
        return response

    async def stream(
        self, adapter: Adapter, *, purpose: Purpose, model: str, **kwargs: Any
    ) -> AsyncIterator[StreamEvent]:
        start = time.monotonic()
        try:
            async for event in adapter.stream(model=model, **kwargs):
                if isinstance(event, StreamDone):
                    await self._record(adapter.provider, model, purpose, True, start, response=event.response)
                yield event
        except ProviderError as exc:
            await self._record(adapter.provider, model, purpose, True, start, error=exc)
            raise

    async def _record(
        self,
        provider: str,
        model: str,
        purpose: Purpose,
        streamed: bool,
        start: float,
        *,
        response: ModelResponse | None = None,
        error: ProviderError | None = None,
    ) -> None:
        usage = response.usage if response else Usage()
        now = self._now()
        row = UsageLog(
            provider=provider,
            model=model,
            purpose=purpose,
            streamed=streamed,
            status="ok" if response else "error",
            error=str(error) if error else None,
            stop_reason=response.stop_reason if response else None,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_tokens=usage.cache_read_tokens,
            cache_write_tokens=usage.cache_write_tokens,
            cost_usd=cost_usd(provider, model, usage, now),
            latency_ms=round((time.monotonic() - start) * 1000),
            created_at=now,
        )
        async with self._sessionmaker.begin() as session:
            session.add(row)
