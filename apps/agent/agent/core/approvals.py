"""核准狀態機（P7-1，企劃書 §10、決策 #120–#123）。

模型只能「送審」：建一筆 pending 紀錄就結束這輪（#121）。之後的每一步都是一次條件式 UPDATE：
從哪個狀態、經什麼事件、到哪個狀態，只寫在 TRANSITIONS 這張表；不在表上的轉換做不到。
同一件事（key）同時最多一筆未結案，新送審把舊的 pending 標成已取代（#122），資料庫的部分唯一索引兜底。
每輪開頭把這段對話還沒結案、或上一輪之後有變化的送審附給模型（#123）。
核准後立即寄（P7-2，#124）：執行器鎖住這一列、交給模組「先對帳再寄」，所以中斷後重跑、重試都只會有一封。

這裡不認識郵件：動作內容（payload）、key、給人看的一行 summary 由模組決定。
"""

from __future__ import annotations

import secrets
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from sqlalchemy import or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from agent.core.untrusted import neutralize
from agent.db.tables import Approval, ApprovalEvent

log = logging.getLogger("agent.approvals")
_TAIPEI = ZoneInfo("Asia/Taipei")
EXPIRY = timedelta(hours=24)
OPEN = ("pending", "approved")

# (現在狀態, 事件) → 新狀態。sent／fail 由核准執行器推進；retry 讓失敗的回到已核准、再跑一次執行器。
TRANSITIONS: Mapping[tuple[str, str], str] = {
    ("pending", "approve"): "approved",
    ("pending", "reject"): "rejected",
    ("pending", "expire"): "expired",
    ("pending", "supersede"): "superseded",
    ("approved", "sent"): "sent",
    ("approved", "fail"): "failed",
    ("failed", "retry"): "approved",
}

# 模組的寄出：先查是否已經寄過（對帳），寄過就回那封的 ID，沒有才寄；失敗丟例外。必須重跑幾次都只寄一封。
Executor = Callable[[Approval], Awaitable[str]]

LABELS = {
    "pending": "等使用者核准",
    "approved": "已核准，寄出中",
    "sent": "已寄出",
    "rejected": "使用者拒絕，沒有寄出",
    "expired": "超過 24 小時沒核准，已過期，沒有寄出",
    "superseded": "已被取代，沒有寄出",
    "failed": "寄出失敗（重試前會先查寄件備份，不會重複寄）",
}

BLOCK_INTRO = "系統記錄的送審狀態（核准或拒絕只能由使用者在 LINE 或網頁按，你改不了）："


class NotFound(LookupError):
    pass


class Conflict(ValueError):
    """這個動作現在做不了（狀態不對、nonce 不符、已過期）；訊息可以直接給人看。"""


@dataclass(frozen=True)
class Requested:
    id: int
    superseded: list[int]
    last_sent_at: datetime | None  # 同一件事上次寄出的時間（追加回覆時告訴使用者，#122）


def view(a: Approval) -> dict[str, Any]:
    return {"id": a.id, "conversation_id": a.conversation_id, "action": a.action, "summary": a.summary,
            "payload": a.payload, "status": a.status, "superseded_by": a.superseded_by, "decided_via": a.decided_via,
            "error": a.error, "expires_at": a.expires_at.isoformat(),
            "decided_at": a.decided_at.isoformat() if a.decided_at else None,
            "sent_at": a.sent_at.isoformat() if a.sent_at else None, "sent_message_id": a.sent_message_id,
            "created_at": a.created_at.isoformat()}


def status_text(a: Approval) -> str:
    if a.status == "superseded" and a.superseded_by:
        return f"已被 #{a.superseded_by} 取代，沒有寄出"
    if a.status == "sent" and a.sent_at:
        return f"已寄出（{a.sent_at.astimezone(_TAIPEI):%m/%d %H:%M}）"
    if a.status == "failed" and a.error:
        return f"寄出失敗：{a.error}（重試前會先查寄件備份，不會重複寄）"
    return LABELS[a.status]


def approvals_block(rows: Sequence[Approval]) -> str:
    """summary 含原信的寄件人與主旨（外部內容），改寫假標記後才放進來。"""
    lines = [f"- #{a.id} {neutralize(a.summary)}：{status_text(a)}" for a in rows]
    return "<approvals>\n" + BLOCK_INTRO + "\n" + "\n".join(lines) + "\n</approvals>"


class ApprovalStore:
    def __init__(self, sessionmaker: async_sessionmaker[AsyncSession],
                 now: Callable[[], datetime] = lambda: datetime.now(UTC), execute: Executor | None = None) -> None:
        self._maker = sessionmaker
        self._now = now
        self._execute = execute

    # ---- 送審 ----

    async def request(self, *, conversation_id: str | None, run_id: str | None, action: str, key: str,
                      summary: str, payload: Mapping[str, Any]) -> Requested:
        """同時有兩個同 key 的送審時，晚到的那個撞到唯一索引，重來一次就會看到先到的那筆並取代它。"""
        for attempt in range(3):
            try:
                return await self._request(conversation_id, run_id, action, key, summary, payload)
            except IntegrityError:
                if attempt == 2:
                    raise
        raise AssertionError("unreachable")

    async def _request(self, conversation_id: str | None, run_id: str | None, action: str, key: str, summary: str,
                       payload: Mapping[str, Any]) -> Requested:
        now = self._now()
        async with self._maker.begin() as s:
            await self._expire_due(s, key=key)
            open_rows = (await s.scalars(select(Approval).where(Approval.key == key, Approval.status.in_(OPEN))
                                         .with_for_update())).all()
            if busy := [a for a in open_rows if a.status == "approved"]:
                raise Conflict(f"同一件事的 #{busy[0].id} 已經核准、正在寄出，等它寄完再送審")
            for old in open_rows:
                await self._move(s, old, "supersede", actor="model", detail="同一件事有新的送審")
            new = Approval(conversation_id=conversation_id, run_id=run_id, action=action, key=key, summary=summary,
                           payload=dict(payload), status="pending", nonce=secrets.token_urlsafe(16),
                           expires_at=now + EXPIRY, created_at=now, updated_at=now)
            s.add(new)
            await s.flush()
            s.add(ApprovalEvent(approval_id=new.id, event="request", before=None, after="pending", actor="model",
                                created_at=now))
            for old in open_rows:
                old.superseded_by = new.id
            last_sent = await s.scalar(select(Approval.sent_at).where(Approval.key == key, Approval.status == "sent")
                                       .order_by(Approval.sent_at.desc()).limit(1))
            return Requested(new.id, [a.id for a in open_rows], last_sent)

    # ---- 狀態推進 ----

    async def decide(self, approval_id: int, event: str, *, actor: str, via: str | None = None,
                     nonce: str | None = None, detail: str | None = None) -> Approval:
        """使用者核准或拒絕（以及執行器回報結果）。nonce 有給就要相符（LINE 按鈕，P7-3）。
        先在另一個交易把到期的改成過期，這樣按到過期的核准會被拒絕，過期紀錄也留得下來。"""
        async with self._maker.begin() as s:
            await self._expire_due(s, approval_id=approval_id)
        async with self._maker.begin() as s:
            a = await s.get(Approval, approval_id, with_for_update=True)
            if a is None:
                raise NotFound(approval_id)
            if nonce is not None and not secrets.compare_digest(nonce, a.nonce):
                raise Conflict("這個按鈕已失效")
            await self._move(s, a, event, actor=actor, via=via, detail=detail)
            return a

    # ---- 執行（P7-2）----

    async def approve(self, approval_id: int, *, via: str, nonce: str | None = None) -> Approval:
        """使用者核准，立即寄出（#124）。回傳寄完（或失敗）後的狀態。"""
        await self.decide(approval_id, "approve", actor="user", via=via, nonce=nonce)
        return await self.run(approval_id)

    async def retry(self, approval_id: int) -> Approval:
        await self.decide(approval_id, "retry", actor="user")
        return await self.run(approval_id)

    async def run(self, approval_id: int) -> Approval:
        """寄出一筆已核准的。整段持有這一列的鎖：另一個執行器（例如重啟補寄）同時跑到就略過，不會兩邊都寄。
        寄出成功但寫回資料庫前當掉，這一列還是 approved，下次重跑時模組的對帳會找到那封、只標成已寄出。"""
        if self._execute is None:
            raise RuntimeError("沒有設定執行器")
        async with self._maker.begin() as s:
            a = await s.scalar(select(Approval).where(Approval.id == approval_id)
                               .with_for_update(skip_locked=True))
            if a is not None and a.status == "approved":
                try:
                    message_id = await self._execute(a)
                except Exception as exc:  # noqa: BLE001 — 寄出失敗記在這一列，由使用者重試
                    log.exception("送審 #%d 寄出失敗", a.id)
                    await self._move(s, a, "fail", actor="system", detail=str(exc)[:300] or type(exc).__name__)
                else:
                    await self._move(s, a, "sent", actor="system", detail=message_id, sent_message_id=message_id)
        async with self._maker() as s:
            a = await s.get(Approval, approval_id)
            if a is None:
                raise NotFound(approval_id)
            return a

    async def recover(self) -> int:
        """服務啟動時：上次核准了、還沒寫成已寄出的，重跑執行器（對帳或補寄）。"""
        async with self._maker() as s:
            ids = (await s.scalars(select(Approval.id).where(Approval.status == "approved"))).all()
        for approval_id in ids:
            await self.run(approval_id)
        return len(ids)

    async def _move(self, s: AsyncSession, a: Approval, event: str, *, actor: str, via: str | None = None,
                    detail: str | None = None, sent_message_id: str | None = None) -> None:
        before = a.status  # UPDATE 執行後 ORM 會把 a.status 同步成新值，先記下來
        after = TRANSITIONS.get((before, event))
        if after is None:
            raise Conflict(f"#{a.id} 目前{status_text(a)}，不能{_VERBS.get(event, event)}")
        now = self._now()
        values: dict[str, Any] = {"status": after, "updated_at": now}
        if event in ("approve", "reject"):
            values |= {"decided_at": now, "decided_via": via}
        if event == "sent":
            values |= {"sent_at": now, "sent_message_id": sent_message_id, "error": None}
        if event == "fail":
            values["error"] = detail
        done = await s.execute(update(Approval).where(Approval.id == a.id, Approval.status == before).values(values))
        if done.rowcount != 1:  # 呼叫端都先鎖了這列；走到這裡表示有人繞過鎖
            raise Conflict(f"#{a.id} 的狀態剛被改過，請重新整理")
        s.add(ApprovalEvent(approval_id=a.id, event=event, before=before, after=after, actor=actor, detail=detail,
                            created_at=now))
        await s.refresh(a)

    async def _expire_due(self, s: AsyncSession, *, key: str | None = None, conversation_id: str | None = None,
                          approval_id: int | None = None) -> None:
        """過期不靠排程：用到時才把到期的 pending 改成 expired（重複跑結果一樣）。"""
        q = select(Approval).where(Approval.status == "pending", Approval.expires_at <= self._now())
        if key is not None:
            q = q.where(Approval.key == key)
        if conversation_id is not None:
            q = q.where(Approval.conversation_id == conversation_id)
        if approval_id is not None:
            q = q.where(Approval.id == approval_id)
        for a in (await s.scalars(q.with_for_update(skip_locked=True))).all():
            await self._move(s, a, "expire", actor="system")

    # ---- 讀取 ----

    async def turn_block(self, s: AsyncSession, conversation_id: str) -> str | None:
        """這輪開頭的送審狀態（#123）：還沒結案的，加上上次告訴模型之後有變化的；記下這次說到哪個狀態。
        在呼叫端的交易裡做，這輪沒送出（交易回滾）就不算說過。"""
        await self._expire_due(s, conversation_id=conversation_id)
        rows = (await s.scalars(select(Approval).where(
            Approval.conversation_id == conversation_id,
            or_(Approval.status.in_(OPEN), Approval.reported_status.is_distinct_from(Approval.status)))
            .order_by(Approval.id))).all()
        if not rows:
            return None
        for a in rows:
            a.reported_status = a.status
        return approvals_block(rows)

    async def list(self, *, status: str | None = None, conversation_id: str | None = None,
                   limit: int = 200) -> list[dict[str, Any]]:
        async with self._maker.begin() as s:
            await self._expire_due(s)
            q = select(Approval).order_by(Approval.id.desc()).limit(limit)
            if status is not None:
                q = q.where(Approval.status == status)
            if conversation_id is not None:
                q = q.where(Approval.conversation_id == conversation_id)
            return [view(a) for a in (await s.scalars(q)).all()]

    async def pending(self, run_id: str) -> list[Approval]:
        """這次執行送審、還在等核准的（LINE 回覆附卡片用，#149）。含 nonce，不要交給網頁。"""
        async with self._maker() as s:
            return list((await s.scalars(select(Approval).where(
                Approval.run_id == run_id, Approval.status == "pending").order_by(Approval.id))).all())


_VERBS = {"approve": "核准", "reject": "拒絕", "expire": "過期", "supersede": "取代", "sent": "標成已寄出",
          "fail": "標成寄出失敗", "retry": "重試"}
