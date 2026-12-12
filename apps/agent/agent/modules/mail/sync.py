"""找出要判讀的新信（決策 #35、#36）。

- 推播：n8n 驗完 Pub/Sub JWT 後把 historyId 轉來。Python 從游標往後呼叫 history.list
  （mail-tools 的 `list_history`，沒登記在權限閘，模型看不到），拿到新進收件匣的信件 ID。
- 游標過期（Gmail 回 404）或每小時排程：用搜尋補抓還沒貼 `AI/已處理` 的信。
- 兩條路都把信件 ID 交給同一個 `process`；它必須冪等（同一封信可能出現不只一次）。
- 推播也帶回收件匣信件被加上的標籤（P6-4，#89），交給 `labels`：使用者在 Gmail 手動改分類就記成修正範例。
- 同一個服務裡同步一次只跑一個（鎖），游標只往前推。
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol

from sqlalchemy import func, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from agent.db.tables import MailSyncState
from agent.modules.mail.tools import LABEL_PREFIX

log = logging.getLogger("agent.mail.sync")

MAILBOX = "me"
DONE_LABEL = f"{LABEL_PREFIX}已處理"
BACKFILL_DAYS = 7
MAX_PAGES = 10  # 一次同步最多翻幾頁（history 每頁 500 筆、搜尋每頁 100 封）


class HistoryExpired(Exception):
    """startHistoryId 太舊，Gmail 回 404。"""


@dataclass(frozen=True)
class Cursor:
    history_id: int
    started_at: datetime


class CursorStore(Protocol):
    async def get(self) -> Cursor | None: ...
    async def init(self, history_id: int) -> None: ...
    async def advance(self, history_id: int) -> None: ...


@dataclass
class DbCursorStore:
    sessionmaker: async_sessionmaker[AsyncSession]
    mailbox: str = MAILBOX

    async def get(self) -> Cursor | None:
        async with self.sessionmaker() as session:
            row = await session.get(MailSyncState, self.mailbox)
            return Cursor(row.history_id, row.started_at) if row else None

    async def init(self, history_id: int) -> None:
        async with self.sessionmaker.begin() as session:
            await session.execute(insert(MailSyncState).values(mailbox=self.mailbox, history_id=history_id)
                                  .on_conflict_do_nothing(index_elements=["mailbox"]))

    async def advance(self, history_id: int) -> None:
        async with self.sessionmaker.begin() as session:
            await session.execute(update(MailSyncState).where(MailSyncState.mailbox == self.mailbox).values(
                history_id=func.greatest(MailSyncState.history_id, history_id), updated_at=func.now()))


ListHistory = Callable[[int, str], Awaitable[Mapping[str, Any]]]  # (startHistoryId, pageToken) → history.list 回應
ListIds = Callable[[str, str], Awaitable[Mapping[str, Any]]]  # (搜尋語法, pageToken) → messages.list 回應
Process = Callable[[list[str]], Awaitable[None]]
LabelAdds = list[tuple[str, list[str]]]  # (信件 ID, 加上的標籤 ID)
OnLabels = Callable[[LabelAdds], Awaitable[None]]


def added_ids(page: Mapping[str, Any]) -> list[str]:
    return [m["message"]["id"] for h in page.get("history", []) for m in h.get("messagesAdded", [])]


def label_adds(page: Mapping[str, Any]) -> LabelAdds:
    return [(h["message"]["id"], list(h.get("labelIds", []))) for rec in page.get("history", [])
            for h in rec.get("labelsAdded", [])]


def backfill_query(started_at: datetime) -> str:
    return f"in:inbox -label:{DONE_LABEL} after:{int(started_at.timestamp())} newer_than:{BACKFILL_DAYS}d"


def _unique(ids: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(ids))


@dataclass
class MailSync:
    list_history: ListHistory
    list_ids: ListIds
    store: CursorStore
    process: Process
    labels: OnLabels | None = None
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def on_push(self, event: Mapping[str, Any]) -> None:
        pushed = int(event["historyId"])
        async with self._lock:
            cursor = await self.store.get()
            if cursor is None:
                await self.store.init(pushed)
                log.info("第一次推播，游標設為 %s；之前的信由補抓處理", pushed)
                return
            if pushed <= cursor.history_id:
                return
            try:
                ids, adds, latest = await self._history_since(cursor.history_id)
            except HistoryExpired:
                log.warning("游標 %s 已過期，改用搜尋補抓", cursor.history_id)
                await self._backfill(cursor)
                await self.store.advance(pushed)
                return
            if ids:
                await self.process(ids)
            if adds and self.labels is not None:
                try:
                    await self.labels(adds)
                except Exception:  # noqa: BLE001 — 收修正範例失敗不能卡住游標
                    log.exception("處理標籤變動失敗")
            await self.store.advance(max(latest, pushed))
            log.info("推播 %s：新信 %d 封，游標 %s → %s", pushed, len(ids), cursor.history_id, max(latest, pushed))

    async def backfill(self, _event: Mapping[str, Any] | None = None) -> None:
        async with self._lock:
            cursor = await self.store.get()
            if cursor is None:
                log.info("還沒收過推播、沒有啟用時間，略過補抓")
                return
            await self._backfill(cursor)

    async def _history_since(self, start: int) -> tuple[list[str], LabelAdds, int]:
        ids: list[str] = []
        adds: LabelAdds = []
        latest, token = start, ""
        for _ in range(MAX_PAGES):
            page = await self.list_history(start, token)
            ids += added_ids(page)
            adds += label_adds(page)
            latest = max(latest, int(page.get("historyId", start)))
            token = page.get("nextPageToken", "")
            if not token:
                break
        return _unique(ids), adds, latest

    async def _backfill(self, cursor: Cursor) -> None:
        query = backfill_query(cursor.started_at)
        ids: list[str] = []
        token = ""
        for _ in range(MAX_PAGES):
            page = await self.list_ids(query, token)
            ids += [m["id"] for m in page.get("messages", [])]
            token = page.get("nextPageToken", "")
            if not token:
                break
        ids = _unique(ids)
        log.info("補抓（%s）：%d 封", query, len(ids))
        if ids:
            await self.process(ids)


# ---- 接上 n8n mail-tools ----

ToolCaller = Callable[[str, dict[str, Any]], Awaitable[str]]


def _is_not_found(error: Exception) -> bool:
    text = str(error)
    return "could not be found" in text or "Requested entity was not found" in text


def mcp_listers(call: ToolCaller) -> tuple[ListHistory, ListIds]:
    """把 mail-tools 的 list_history／list_message_ids 包成 MailSync 要的函式（n8n 原樣回傳 Gmail JSON）。"""

    async def list_history(start: int, token: str) -> Mapping[str, Any]:
        try:
            raw = await call("list_history", {"start_history_id": str(start), "page_token": token})
        except Exception as exc:
            if _is_not_found(exc):
                raise HistoryExpired(str(exc)) from exc
            raise
        return n8n_json(raw)

    async def list_ids(query: str, token: str) -> Mapping[str, Any]:
        return n8n_json(await call("list_message_ids", {"query": query, "page_token": token}))

    return list_history, list_ids


def n8n_json(raw: str) -> Mapping[str, Any]:
    data = json.loads(raw) if raw.strip() else {}
    # n8n 的 HTTP Request Tool 有時把單一回應包成一個元素的陣列
    if isinstance(data, list):
        data = data[0] if data else {}
    return data
