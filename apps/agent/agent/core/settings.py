"""設定頁（P4-4，決策 #23、#33、#40、#48、#49）：模式與備援順序、上限、用量；供應商只看狀態不改金鑰。

設定存在 model_modes／settings 兩張表，沒有列就用程式預設值；每次用到時才讀，改完下一次執行就生效。
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from typing import Any, get_args
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from agent.core.loop import Limits
from agent.db.tables import ModelMode, Provider, Setting, UsageLog
from agent.providers.catalog import CATALOG_BY_MODEL
from agent.providers.discovery import NEEDS_KEY, PROVIDERS, ProviderCheck
from agent.providers.keys import key_hint, provider_keys
from agent.providers.messages import Effort
from agent.providers.registry import MenuItem
from agent.providers.routing import AUTO_BY_PURPOSE, DEFAULT_MODES, ModelKey, ModeSpec

TAIPEI = ZoneInfo("Asia/Taipei")
EFFORTS: tuple[str, ...] = get_args(Effort)
PROVIDER_LABELS = {"anthropic": "Anthropic", "gemini": "Google Gemini", "ollama": "Ollama（本機）"}
BUDGET_KEY = "budget"


class SettingsError(ValueError):
    pass


class Budget(BaseModel):
    """費用與步數上限（決策 #33、#40、#49）。"""

    model_config = ConfigDict(frozen=True)

    chat_max_steps: int = Field(25, ge=1, le=100)
    chat_max_cost_usd: Decimal = Field(Decimal("1"), gt=0, le=20)
    triage_daily_usd: Decimal = Field(Decimal("0.5"), ge=0, le=10)
    monthly_usd: Decimal | None = Field(Decimal("30"), gt=0, le=1000)  # None＝不設每月上限

    @property
    def chat_limits(self) -> Limits:
        return Limits(max_steps=self.chat_max_steps, max_cost_usd=self.chat_max_cost_usd)


def validate_mode(mode_id: str, candidates: Sequence[Sequence[str]], effort: str | None, fallback: str | None,
                  known: set[ModelKey]) -> ModeSpec:
    """設定頁送來的模式設定 → ModeSpec；不合理就丟 SettingsError（訊息直接給使用者看）。"""
    if mode_id not in DEFAULT_MODES:
        raise SettingsError(f"沒有這個模式：{mode_id}")
    keys: list[ModelKey] = []
    for c in candidates:
        if len(c) != 2:
            raise SettingsError("模型要寫成 [provider, model_id]")
        key = (str(c[0]), str(c[1]))
        if key not in known:
            raise SettingsError(f"模型清單裡沒有 {key[0]}/{key[1]}")
        if key in keys:
            raise SettingsError(f"{key[1]} 重複了")
        keys.append(key)
    if not keys:
        raise SettingsError("至少要有一個模型")
    if effort is not None and effort not in EFFORTS:
        raise SettingsError(f"思考程度只能是 {'、'.join(EFFORTS)}")
    if fallback is not None:
        if fallback not in DEFAULT_MODES:
            raise SettingsError(f"沒有這個備援模式：{fallback}")
        if fallback == mode_id:
            raise SettingsError("備援模式不能是自己")
    if mode_id == "local":
        # 敏感信件一律走本地模式（企劃書 §08）：這裡放進雲端模型或備援，敏感內容就可能送上雲端
        if any(p != "ollama" for p, _ in keys):
            raise SettingsError("本地模式只能放本機（Ollama）模型")
        if fallback is not None:
            raise SettingsError("本地模式不能設備援：本機模型不能用時寧可失敗，也不把敏感內容送上雲端")
    return ModeSpec(label=DEFAULT_MODES[mode_id].label, candidates=tuple(keys), effort=effort, fallback=fallback)


def month_start(now: datetime) -> datetime:
    local = now.astimezone(TAIPEI)
    return datetime.combine(local.date().replace(day=1), time(), TAIPEI)


@dataclass(frozen=True)
class ChatConfig:
    modes: Mapping[str, ModeSpec]
    limits: Limits
    capped: bool  # 本月費用已達上限：對話一律改用快速模式


class SettingsStore:
    def __init__(self, sessionmaker: async_sessionmaker[AsyncSession],
                 now: Callable[[], datetime] = lambda: datetime.now(UTC)) -> None:
        self._sessionmaker = sessionmaker
        self.now = now

    # ---- 模式 ----

    async def _mode_rows(self) -> dict[str, ModelMode]:
        async with self._sessionmaker() as s:
            return {r.id: r for r in (await s.scalars(select(ModelMode))).all()}

    async def modes(self) -> dict[str, ModeSpec]:
        rows = await self._mode_rows()
        out = dict(DEFAULT_MODES)
        for mode_id, r in rows.items():
            if mode_id in out:
                out[mode_id] = ModeSpec(label=out[mode_id].label, candidates=tuple(tuple(c) for c in r.candidates),
                                        effort=r.effort, fallback=r.fallback)
        return out

    async def customized(self) -> set[str]:
        return set(await self._mode_rows())

    async def save_mode(self, mode_id: str, spec: ModeSpec) -> None:
        values = {"candidates": [list(c) for c in spec.candidates], "effort": spec.effort, "fallback": spec.fallback,
                  "updated_at": self.now()}
        async with self._sessionmaker.begin() as s:
            await s.execute(insert(ModelMode).values(id=mode_id, **values)
                            .on_conflict_do_update(index_elements=["id"], set_=values))

    async def reset_mode(self, mode_id: str) -> None:
        async with self._sessionmaker.begin() as s:
            await s.execute(delete(ModelMode).where(ModelMode.id == mode_id))

    # ---- 上限 ----

    async def budget(self) -> Budget:
        async with self._sessionmaker() as s:
            row = await s.get(Setting, BUDGET_KEY)
        return Budget.model_validate(row.value) if row else Budget()

    async def save_budget(self, budget: Budget) -> None:
        values = {"value": budget.model_dump(mode="json"), "updated_at": self.now()}
        async with self._sessionmaker.begin() as s:
            await s.execute(insert(Setting).values(key=BUDGET_KEY, **values)
                            .on_conflict_do_update(index_elements=["key"], set_=values))

    async def month_spent(self) -> Decimal:
        """本月（台北時間）所有用途的模型費用。"""
        async with self._sessionmaker() as s:
            total = await s.scalar(select(func.coalesce(func.sum(UsageLog.cost_usd), 0))
                                   .where(UsageLog.created_at >= month_start(self.now())))
        return Decimal(total)

    async def chat_config(self) -> ChatConfig:
        budget = await self.budget()
        capped = budget.monthly_usd is not None and await self.month_spent() >= budget.monthly_usd
        return ChatConfig(modes=await self.modes(), limits=budget.chat_limits, capped=capped)

    # ---- 用量（企劃書 §08：設定頁看每日與每月） ----

    async def usage(self, days: int = 30) -> dict[str, Any]:
        now = self.now()
        today = now.astimezone(TAIPEI).date()
        first = today - timedelta(days=days - 1)
        since = min(datetime.combine(first, time(), TAIPEI), month_start(now))
        day = func.date(func.timezone("Asia/Taipei", UsageLog.created_at)).label("day")
        cost = func.coalesce(func.sum(UsageLog.cost_usd), 0)
        async with self._sessionmaker() as s:
            daily = (await s.execute(select(day, UsageLog.purpose, cost.label("cost"))
                                     .where(UsageLog.created_at >= since).group_by(day, UsageLog.purpose))).all()
            models = (await s.execute(
                select(UsageLog.provider, UsageLog.model, func.count().label("calls"),
                       func.sum(UsageLog.input_tokens + UsageLog.cache_read_tokens + UsageLog.cache_write_tokens)
                       .label("input"),
                       func.sum(UsageLog.output_tokens).label("output"), cost.label("cost"))
                .where(UsageLog.created_at >= month_start(now))
                .group_by(UsageLog.provider, UsageLog.model).order_by(cost.desc()))).all()

        by_day: dict[date, dict[str, Decimal]] = {}
        month: dict[str, Decimal] = {}
        first_of_month = month_start(now).date()
        for d, purpose, c in daily:
            by_day.setdefault(d, {})[purpose] = Decimal(c)
            if d >= first_of_month:
                month[purpose] = month.get(purpose, Decimal(0)) + Decimal(c)
        budget = await self.budget()
        spent = sum(month.values(), Decimal(0))
        return {
            "days": [{"date": (first + timedelta(days=i)).isoformat(),
                      "by_purpose": {k: str(v) for k, v in by_day.get(first + timedelta(days=i), {}).items()}}
                     for i in range(days)],
            "month": {"start": first_of_month.isoformat(), "spent": str(spent),
                      "cap": None if budget.monthly_usd is None else str(budget.monthly_usd),
                      "capped": budget.monthly_usd is not None and spent >= budget.monthly_usd,
                      "by_purpose": {k: str(v) for k, v in sorted(month.items(), key=lambda kv: -kv[1])},
                      "by_model": [{"provider": r.provider, "model": r.model, "calls": r.calls, "input": r.input or 0,
                                    "output": r.output or 0, "cost": str(r.cost)} for r in models]},
        }


# ---- 設定頁要看的整包資料 ----

def provider_rows(rows: Iterable[Provider], menu: Sequence[MenuItem], keys: Mapping[str, str]) -> list[dict[str, Any]]:
    by_name = {r.name: r for r in rows}
    out = []
    for name in PROVIDERS:
        r = by_name.get(name)
        out.append({
            "name": name,
            "label": PROVIDER_LABELS[name],
            "needs_key": name in NEEDS_KEY,
            "key_hint": key_hint(keys.get(name)),
            "status": r.status if r else "unknown",
            "error": r.last_error if r else None,
            "checked_at": r.checked_at.isoformat() if r else None,
            "last_connected_at": r.last_connected_at.isoformat() if r and r.last_connected_at else None,
            "models": sum(1 for m in menu if m.provider == name and m.selectable),
        })
    return out


def model_rows(menu: Sequence[MenuItem], today: date) -> list[dict[str, Any]]:
    out = []
    for m in menu:
        entry = CATALOG_BY_MODEL.get((m.provider, m.model_id))
        price = entry.price_for(0, today) if entry else None
        out.append({**m.model_dump(), "price": None if m.provider == "ollama" else (
            {"input": str(price.input), "output": str(price.output)} if price else None)})
    return out


def mode_rows(modes: Mapping[str, ModeSpec], customized: set[str]) -> list[dict[str, Any]]:
    return [{"id": mode_id, "label": spec.label, "candidates": [list(c) for c in spec.candidates],
             "effort": spec.effort, "fallback": spec.fallback, "customized": mode_id in customized,
             "default": {"candidates": [list(c) for c in DEFAULT_MODES[mode_id].candidates],
                         "effort": DEFAULT_MODES[mode_id].effort, "fallback": DEFAULT_MODES[mode_id].fallback}}
            for mode_id, spec in modes.items()]


@dataclass
class SettingsService:
    store: SettingsStore
    sessionmaker: async_sessionmaker[AsyncSession]
    menu: Callable[[], Awaitable[list[MenuItem]]]
    reload_providers: Callable[[], Awaitable[list[ProviderCheck]]]  # 重讀金鑰、重建 Adapter、重新偵測

    async def providers(self) -> list[dict[str, Any]]:
        async with self.sessionmaker() as s:
            rows = (await s.scalars(select(Provider))).all()
        return provider_rows(rows, await self.menu(), provider_keys())

    async def overview(self) -> dict[str, Any]:
        menu = await self.menu()
        return {
            "providers": await self.providers(),
            "models": model_rows(menu, self.store.now().astimezone(UTC).date()),
            "modes": mode_rows(await self.store.modes(), await self.store.customized()),
            "auto": dict(AUTO_BY_PURPOSE),
            "efforts": list(EFFORTS),
            "budget": (await self.store.budget()).model_dump(mode="json"),
            "budget_defaults": Budget().model_dump(mode="json"),
        }

    async def save_mode(self, mode_id: str, candidates: Sequence[Sequence[str]], effort: str | None,
                        fallback: str | None) -> None:
        known = {(m.provider, m.model_id) for m in await self.menu()}
        await self.store.save_mode(mode_id, validate_mode(mode_id, candidates, effort, fallback, known))

    async def reset_mode(self, mode_id: str) -> None:
        if mode_id not in DEFAULT_MODES:
            raise SettingsError(f"沒有這個模式：{mode_id}")
        await self.store.reset_mode(mode_id)
