"""LINE 對話（決策 #127–#131）：LINE 是 agent 的另一個入口，跟網頁共用同一套對話。

n8n D 驗完簽章、確認是本人後，把每則事件轉到 /internal/events/line（收下就回 202，這裡在背景處理）：
- 分段：最近一段 LINE 對話 30 分鐘內有動靜（網頁上的也算）就接著聊，否則開新的；「/新對話」手動重來
- 只走 Hermes：使用者在網頁把那段改成別的模型，LINE 就開新的一段，不讓其他引擎的回覆送上 LINE
- 回覆：PATIENCE 秒內做完用 reply token（免費）；做不完先回「還在處理」，做完再 push（計每月額度）
- 內容原樣送出（#129），只把 Markdown 記號拿掉，LINE 不會排版
- 送審（#149、#150）：這次執行送審的信，卡片跟回覆一起送出；按卡片上的按鈕（postback）就核准寄出或不寄
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections import deque
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

from sqlalchemy import select

from agent.approvals.flex import approval_card, parse_postback
from agent.core import hermes
from agent.core.approvals import ApprovalStore, Conflict, NotFound
from agent.core.chat import BadRequest, Busy, ChatService
from agent.db.tables import ChatRun, Conversation, ConversationMessage
from agent.providers.messages import Message

log = logging.getLogger("agent.line")

CHANNEL = "line"
IDLE = timedelta(minutes=30)
PATIENCE = 50.0  # reply token 要在收到事件後一分鐘內用掉
GIVE_UP = 30 * 60.0  # 慢的工作最多等多久，再久就不推了（執行本身照跑，網頁看得到）
NEW = frozenset({"/新對話", "/new"})
TEXT_LIMIT = 5000  # LINE 一則文字訊息的上限
MAX_MESSAGES = 5

WORKING = "還在處理，做完會推給你。"
TEXT_ONLY = "目前只看得懂文字訊息。"
STARTED = "好，接下來是新的對話。"
BUSY = "Hermes 正在處理別的問題，等它回覆後再傳一次。"
NO_HERMES = "LINE 對話要接上 Hermes 才能用。"
NO_REPLY = "（這次沒有回覆）"
TOO_LONG = "\n\n（後面太長了，請到網頁看完整回覆）"
MAX_CARDS = 2  # 一次回覆最多附幾張送審卡片；其餘到網頁「待核准」看
MORE_CARDS = "\n\n（還有 {n} 張送審卡片，請到網頁「待核准」看）"
DEAD_BUTTON = "這個按鈕已失效。"

Send = Callable[[list[dict[str, Any]]], Awaitable[Any]]
Reply = Callable[[str, list[dict[str, Any]]], Awaitable[Any]]

_FENCE = re.compile(r"^```.*$", re.M)
_HEADING = re.compile(r"^#{1,6}\s+", re.M)
_BOLD = re.compile(r"(\*\*|__)(.+?)\1", re.S)
_LINK = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
_CODE = re.compile(r"`([^`\n]+)`")


def plain(text: str) -> str:
    """LINE 不排版 Markdown：拿掉記號，留下內容。"""
    text = _FENCE.sub("", text)
    text = _HEADING.sub("", text)
    text = _BOLD.sub(r"\2", text)
    text = _LINK.sub(r"\1（\2）", text)
    text = _CODE.sub(r"\1", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def messages(text: str, limit: int = MAX_MESSAGES) -> list[dict[str, Any]]:
    """切成 LINE 文字訊息：每則最多 TEXT_LIMIT 字，盡量在段落之間切，最多 limit 則。"""
    chunks: list[str] = []
    rest = text.strip() or NO_REPLY
    while rest and len(chunks) < limit:
        if len(rest) <= TEXT_LIMIT:
            chunks.append(rest)
            rest = ""
            break
        cut = rest.rfind("\n\n", 0, TEXT_LIMIT)
        cut = cut if cut > TEXT_LIMIT // 2 else TEXT_LIMIT
        chunks.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip()
    if rest:
        chunks[-1] = chunks[-1][:TEXT_LIMIT - len(TOO_LONG)].rstrip() + TOO_LONG
    return [{"type": "text", "text": c} for c in chunks]


@dataclass
class LineChat:
    chat: ChatService
    reply: Reply
    push: Send
    patience: float = PATIENCE
    give_up: float = GIVE_UP
    idle: timedelta = IDLE
    approvals: ApprovalStore | None = None
    _seen: deque[str] = field(default_factory=lambda: deque(maxlen=500))

    async def on_event(self, event: Mapping[str, Any]) -> None:
        event_id = str(event.get("event_id") or "")
        if event_id in self._seen:  # LINE 重送同一個事件
            return
        if event_id:
            self._seen.append(event_id)
        token = str(event.get("reply_token") or "")
        if event.get("type") == "postback":
            return await self._answer(token, await self.button(str(event.get("postback") or "")))
        text = event.get("text")
        if event.get("type") != "message" or not isinstance(text, str) or not text.strip():
            return await self._answer(token, TEXT_ONLY)
        if self.chat.deps.hermes_chat is None:
            return await self._answer(token, NO_HERMES)
        text = text.strip()
        if text in NEW:
            await self._new()
            return await self._answer(token, STARTED)
        try:
            run_id = (await self.chat.send(await self._current() or await self._new(), text))["run_id"]
        except Busy:
            return await self._answer(token, BUSY)
        except BadRequest as exc:
            return await self._answer(token, str(exc))
        if await self._wait(run_id, self.patience):
            return await self._answer(token, await self.result(run_id), await self.cards(run_id))
        await self._answer(token, WORKING)
        if await self._wait(run_id, self.give_up):
            await self._send(self.push, await self.result(run_id), await self.cards(run_id))

    async def button(self, data: str) -> str:
        """按了送審卡片上的按鈕：核准就立即寄（#150），回這筆最後的狀態。"""
        parsed = parse_postback(data)
        if parsed is None or self.approvals is None:
            return DEAD_BUTTON
        act, approval_id, nonce = parsed
        try:
            if act == "approve":
                a = await self.approvals.approve(approval_id, via=CHANNEL, nonce=nonce)
            else:
                a = await self.approvals.decide(approval_id, "reject", actor="user", via=CHANNEL, nonce=nonce)
        except NotFound:
            return f"找不到送審 #{approval_id}。"
        except Conflict as exc:
            return str(exc)
        return {
            "sent": f"#{a.id} 已寄出：{a.summary}",
            "rejected": f"#{a.id} 不寄了。",
            "failed": f"#{a.id} 寄出失敗：{a.error}。重試前會先查寄件備份，不會重複寄；請到網頁按重試。",
        }.get(a.status, f"#{a.id} 已核准，寄出中。")

    async def cards(self, run_id: str) -> tuple[list[dict[str, Any]], str]:
        """這次執行送審的卡片，以及放不下時接在文字後面的說明。"""
        if self.approvals is None:
            return [], ""
        rows = await self.approvals.pending(run_id)
        shown = [approval_card(a.id, a.nonce, a.action, a.payload).to_line() for a in rows[-MAX_CARDS:]]
        return shown, MORE_CARDS.format(n=len(rows) - len(shown)) if len(rows) > len(shown) else ""

    async def _new(self) -> str:
        return (await self.chat.create(model=hermes.SELECTION, channel=CHANNEL))["id"]

    async def _current(self) -> str | None:
        since = self.chat.deps.now() - self.idle
        async with self.chat.deps.sessionmaker() as s:
            return await s.scalar(select(Conversation.id).where(
                Conversation.channel == CHANNEL, Conversation.model == hermes.SELECTION,
                Conversation.updated_at >= since).order_by(Conversation.updated_at.desc()).limit(1))

    async def _wait(self, run_id: str, seconds: float) -> bool:
        async def drain() -> None:
            async for _ in self.chat.events(run_id):
                pass

        try:
            await asyncio.wait_for(drain(), seconds)
        except TimeoutError:
            return False
        return True

    async def result(self, run_id: str) -> str:
        """這次執行回了什麼：模型的文字，加上暫停或失敗的說明。"""
        async with self.chat.deps.sessionmaker() as s:
            run = await s.get(ChatRun, run_id)
            rows = (await s.scalars(select(ConversationMessage).where(
                ConversationMessage.run_id == run_id, ConversationMessage.role == "assistant")
                .order_by(ConversationMessage.id))).all()
        said = [t for r in rows if (t := Message.model_validate({"role": r.role, "content": r.content}).text.strip())]
        if run is not None and run.error:
            said.append(run.error[:300])
        return plain("\n\n".join(said))

    async def _answer(self, token: str, text: str, cards: tuple[list[dict[str, Any]], str] = ([], "")) -> None:
        if token:
            try:
                return await self._send(lambda m: self.reply(token, m), text, cards)
            except Exception:  # noqa: BLE001 — reply token 過期或用過，改用推播
                log.warning("LINE reply 失敗，改用推播", exc_info=True)
        await self._send(self.push, text, cards)

    @staticmethod
    async def _send(send: Send, text: str, cards: tuple[list[dict[str, Any]], str] = ([], "")) -> None:
        flex, note = cards
        await send(messages(text + note, MAX_MESSAGES - len(flex)) + flex)
