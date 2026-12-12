"""模型登錄表：把偵測結果寫進 providers／model_registry，並組出前端的模型選單（企劃書 §08）。"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime

from pydantic import BaseModel, ConfigDict
from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from agent.db.tables import Provider, RegisteredModel
from agent.providers.catalog import CATALOG, CatalogEntry
from agent.providers.discovery import ProviderCheck, check_all
from agent.providers.keys import provider_keys


async def save_checks(session: AsyncSession, checks: Iterable[ProviderCheck], now: datetime) -> None:
    """寫入一次偵測結果。重跑同一份結果會得到相同的資料（可重試）。"""
    for check in checks:
        connected = check.status == "connected"
        values = {"status": check.status, "last_error": check.error, "checked_at": now}
        if connected:
            values["last_connected_at"] = now
        await session.execute(
            insert(Provider).values(name=check.provider, **values).on_conflict_do_update(index_elements=["name"], set_=values)
        )
        if not connected:
            continue  # 連不上時保留上次看到的模型，選單會依供應商狀態顯示「未連線」

        for m in check.models:
            row = {
                "display_name": m.display_name,
                "context_window": m.context_window,
                "max_output": m.max_output,
                "supports_tools": m.tools,
                "supports_vision": m.vision,
                "supports_thinking": m.thinking,
                "available": True,
                "raw": m.raw,
                "last_seen_at": now,
            }
            await session.execute(
                insert(RegisteredModel)
                .values(provider=m.provider, model_id=m.model_id, **row)
                .on_conflict_do_update(index_elements=["provider", "model_id"], set_=row)
            )
        await session.execute(
            update(RegisteredModel)
            .where(RegisteredModel.provider == check.provider)
            .where(RegisteredModel.model_id.not_in([m.model_id for m in check.models]))
            .values(available=False)
        )


async def refresh(sessionmaker: async_sessionmaker[AsyncSession], now: datetime,
                  keys: Mapping[str, str] | None = None) -> list[ProviderCheck]:
    """偵測三家供應商並寫進登錄表；常駐服務每 6 小時、設定頁「重新偵測」、命令列腳本都用這個（決策 #20、#48）。"""
    checks = await check_all(provider_keys() if keys is None else keys)
    async with sessionmaker.begin() as session:
        await save_checks(session, checks, now)
    return checks


async def load_registry(session: AsyncSession) -> tuple[dict[str, str], list[RegisteredModel]]:
    statuses = {p.name: p.status for p in (await session.scalars(select(Provider))).all()}
    models = list((await session.scalars(select(RegisteredModel))).all())
    return statuses, models


class MenuItem(BaseModel):
    model_config = ConfigDict(frozen=True)

    provider: str
    model_id: str
    label: str
    selectable: bool
    note: str | None = None  # 不能選的原因，前端顯示成灰色
    context_window: int | None = None
    vision: bool | None = None
    thinking: bool | None = None


def _pick(override: bool | None, detected: bool | None) -> bool | None:
    return override if override is not None else detected


def build_menu(
    statuses: Mapping[str, str],
    models: Sequence[RegisteredModel],
    catalog: Sequence[CatalogEntry] = CATALOG,
) -> list[MenuItem]:
    """選單＝目錄裡的雲端模型＋支援工具呼叫的 Ollama 模型（決策 #21）。"""
    by_key = {(m.provider, m.model_id): m for m in models}
    items = []
    for entry in catalog:
        m = by_key.get((entry.provider, entry.model_id))
        connected = statuses.get(entry.provider) == "connected"
        note = None if connected else "未連線"
        if connected and not (m and m.available):
            note = "供應商未提供此模型"
        items.append(
            MenuItem(
                provider=entry.provider,
                model_id=entry.model_id,
                label=entry.label,
                selectable=note is None,
                note=note,
                context_window=m.context_window if m else None,
                vision=_pick(entry.vision, m.supports_vision if m else None),
                thinking=m.supports_thinking if m else None,
            )
        )

    local = sorted((m for m in models if m.provider == "ollama" and m.supports_tools), key=lambda m: m.model_id)
    ollama_up = statuses.get("ollama") == "connected"
    for m in local:
        note = None if ollama_up and m.available else ("未連線" if not ollama_up else "模型已移除")
        items.append(
            MenuItem(
                provider="ollama",
                model_id=m.model_id,
                label=m.display_name,
                selectable=note is None,
                note=note,
                context_window=m.context_window,
                vision=m.supports_vision,
                thinking=m.supports_thinking,
            )
        )
    return items
