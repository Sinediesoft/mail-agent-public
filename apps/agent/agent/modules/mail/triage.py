"""自動判讀固定流程（企劃書 §06、決策 #37–#40）：Python 讀信 → 規則判敏感 → 分類器分類 → Python 貼標籤。

- 程序記憶（P6-4，#87–#90）：使用者的分類規則可以把寄件人加進敏感清單、指定分類（可疑仍優先）；
  使用者改過分類的相似信件附給分類器參考

- 模型只看信、只回分類；讀信與貼標籤都由 Python 經權限閘（用途 triage、白名單 TRIAGE_TOOLS）呼叫
- 冪等：已完成的信直接略過；已分類但標籤沒貼上的信只補貼標籤，不重新花錢分類
- 一封信失敗不影響其他信；失敗 3 次就不再自動重試（狀態 failed，留錯誤訊息）
- 每天（台北時間）判讀費用或次數到上限就停，剩下的信留給補抓；次數上限是給不算錢的 Hermes 訂閱（#132）
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from decimal import Decimal
from typing import Any
from uuid import uuid4

from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from agent.core.gate import Gate, ToolCaller
from agent.db.tables import ClassificationRecord, EmailRecord, UsageLog
from agent.modules.mail.classify import Classifier
from agent.modules.mail.formatting import parse_message, unwrap
from agent.modules.mail.procedural import Prepared, Procedures, labels_for, upsert_email
from agent.modules.mail.prompts import TAIPEI
from agent.modules.mail.sensitive import sensitive_reason
from agent.modules.mail.tools import TRIAGE_TOOLS
from agent.providers.messages import ToolCallBlock

log = logging.getLogger("agent.mail.triage")

DAILY_BUDGET_USD = Decimal("0.5")  # 決策 #40
DAILY_CALLS = 200  # 平常一天幾十封；擋垃圾信洪水用完 Codex 額度、讓對話一直等 Hermes
MAX_ATTEMPTS = 3


class MessageGone(Exception):
    """信已經被刪除（Gmail 404）。"""


@dataclass
class GateTools:
    """經權限閘讀信、貼標籤（寫 tool_calls，參數照樣檢查）。"""

    gate: Gate
    caller: ToolCaller

    async def _run(self, name: str, args: dict[str, Any], run_id: str) -> str:
        call = ToolCallBlock(id=f"triage-{uuid4().hex[:8]}", name=name, arguments=args)
        result = await self.gate.run(call, allowed=TRIAGE_TOOLS, caller=self.caller, purpose="triage",
                                     run_id=run_id, raw=True)
        text = result.content[0].text
        if result.is_error:
            if "could not be found" in text or "Requested entity was not found" in text:
                raise MessageGone(text[:200])
            raise RuntimeError(text[:500])
        return text

    async def read(self, message_id: str, run_id: str) -> dict[str, Any]:
        return unwrap(await self._run("get_email", {"message_id": message_id}, run_id))

    async def label(self, message_id: str, labels: list[str], run_id: str) -> None:
        await self._run("add_labels", {"message_id": message_id, "labels": labels}, run_id)


Reader = Callable[[str, str], Awaitable[dict[str, Any]]]
Labeler = Callable[[str, list[str], str], Awaitable[None]]


@dataclass
class Triage:
    sessionmaker: async_sessionmaker[AsyncSession]
    classifier: Classifier
    read: Reader
    label: Labeler
    daily_budget: Decimal = DAILY_BUDGET_USD
    daily_calls: int = DAILY_CALLS
    procedures: Procedures | None = None  # 程序記憶（P6-4）；沒有就只靠內建規則與分類器
    now: Callable[[], datetime] = lambda: datetime.now(TAIPEI)
    pause_sensitive: bool = False

    async def process(self, ids: list[str]) -> None:
        run_id = f"triage-{uuid4().hex[:12]}"
        counts: dict[str, int] = {}
        for message_id in ids:
            spent, calls = await self.used_today()
            if spent >= self.daily_budget or calls >= self.daily_calls:
                log.warning("今天判讀已花 US$%s、呼叫模型 %d 次，達上限（US$%s、%d 次）；剩下 %d 封留給補抓",
                            spent, calls, self.daily_budget, self.daily_calls, len(ids) - sum(counts.values()))
                break
            outcome = await self.one(message_id, run_id)
            counts[outcome] = counts.get(outcome, 0) + 1
        log.info("判讀 %s：%s", run_id, "、".join(f"{k} {v}" for k, v in counts.items()) or "沒有信")

    async def used_today(self) -> tuple[Decimal, int]:
        """今天（台北時間）判讀的費用與模型呼叫次數。"""
        start = datetime.combine(self.now().astimezone(TAIPEI).date(), time(), TAIPEI)
        async with self.sessionmaker() as session:
            total, calls = (await session.execute(
                select(func.coalesce(func.sum(UsageLog.cost_usd), 0), func.count()).where(
                    UsageLog.purpose == "triage", UsageLog.created_at >= start,
                    UsageLog.created_at < start + timedelta(days=1)))).one()
        return Decimal(total), calls

    async def one(self, message_id: str, run_id: str) -> str:
        """回傳結果：done／skipped／gone／failed。"""
        async with self.sessionmaker() as session:
            row = await session.get(EmailRecord, message_id)
            latest = await session.scalar(select(ClassificationRecord).where(
                ClassificationRecord.message_id == message_id).order_by(ClassificationRecord.id.desc()).limit(1))
        if row and (row.status in ("done", "gone", "paused", "manual") or row.attempts >= MAX_ATTEMPTS):
            return "skipped"
        summary = None
        try:
            if latest is None:
                latest, summary = await self._classify(message_id, run_id)
                if latest is None:
                    return "paused"
            await self.label(message_id, labels_for(latest.category), run_id)
        except MessageGone:
            await self._finish(message_id, "gone", "信件已不存在")
            return "gone"
        except Exception as exc:  # noqa: BLE001 — 一封失敗不影響其他信
            log.exception("判讀 %s 失敗", message_id)
            await self._finish(message_id, "failed", f"{type(exc).__name__}: {exc}"[:2000], failed=True)
            return "failed"
        async with self.sessionmaker.begin() as session:
            await session.execute(update(ClassificationRecord).where(ClassificationRecord.id == latest.id)
                                  .values(labeled_at=func.now()))
        await self._finish(message_id, "done", None)
        log.info("%s → %s%s%s", message_id, latest.category, "（敏感）" if latest.sensitive else "",
                 f"：{summary}" if summary else "（只補貼標籤）" if summary is None else "")
        return "done"

    async def _classify(self, message_id: str, run_id: str) -> tuple[ClassificationRecord | None, str | None]:
        raw = await self.read(message_id, run_id)
        email = parse_message(raw)
        prep = await self.procedures.prepare(email) if self.procedures else Prepared()
        reason = sensitive_reason(email) or (f"分類規則 #{prep.sensitive_rule.id}" if prep.sensitive_rule else None)
        async with self.sessionmaker.begin() as session:
            await upsert_email(session, email, raw, vector=prep.vector,
                               model=self.procedures.model if self.procedures else "")
            if reason and self.pause_sensitive:
                paused = await session.execute(update(EmailRecord).where(
                    EmailRecord.message_id == message_id,
                    EmailRecord.status.not_in(("done", "gone", "paused", "manual")),
                ).values(status="paused", error=None, updated_at=func.now()).returning(EmailRecord.message_id))
                if paused.scalar_one_or_none() is not None:
                    session.add(ClassificationRecord(
                        message_id=message_id, category="其他", sensitive=True, sensitive_reason=reason,
                        classifier="policy"))
                return None, None
        result = await self.classifier.classify(email, sensitive=reason is not None, examples=prep.examples)
        category, rule_id = prep.apply(result.category)
        async with self.sessionmaker.begin() as session:
            record = ClassificationRecord(
                message_id=message_id, category=category, sensitive=reason is not None,
                sensitive_reason=reason, classifier=result.classifier, provider=result.provider,
                model=result.model, confidence=result.confidence, rule_id=rule_id)
            session.add(record)
            await session.execute(update(EmailRecord).where(EmailRecord.message_id == message_id)
                                  .values(summary=result.summary or None, updated_at=func.now()))
        return record, result.summary

    async def _finish(self, message_id: str, status: str, error: str | None, *, failed: bool = False) -> None:
        values: dict[str, Any] = {"status": status, "error": error, "updated_at": func.now()}
        async with self.sessionmaker.begin() as session:
            stmt = insert(EmailRecord).values(message_id=message_id, status=status, error=error,
                                              attempts=1 if failed else 0)
            if failed:
                values["attempts"] = EmailRecord.attempts + 1
            await session.execute(stmt.on_conflict_do_update(index_elements=["message_id"], set_=values))
