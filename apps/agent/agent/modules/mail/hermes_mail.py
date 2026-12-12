"""Hermes 對話能讀的信：只有 範例求職平台 人力銀行寄來的，而且不含敏感內容。也只能替這些信建回信草稿（#139），不會寄出。
寄信只能送審新信（#138）：收件人與內容來自使用者，使用者在網頁或 LINE 按核准才寄。

Hermes 的模型在雲端，所以篩選放在權限閘裡面：n8n 回來的原始信件先經過這裡，通過的才變成給模型看的文字。
判斷不出來一律當成不能讀，錯誤訊息也不帶原始內容。
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import replace
from email.utils import getaddresses
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from agent.core.approvals import ApprovalStore
from agent.core.gate import Gate, Recorder, ToolCaller, spec_from_mcp
from agent.core.hermes import ReadTool
from agent.db.tables import ChatRun
from agent.modules.mail import approval
from agent.modules.mail.formatting import FORMATTERS, Email, parse_message, render_email, unwrap
from agent.modules.mail.sensitive import sensitive_reason, sensitive_text_reason
from agent.modules.mail.tools import RULES
from agent.providers.messages import ToolCallBlock, ToolResultBlock

log = logging.getLogger("agent.hermes")

DOMAIN = "jobs.example.com"
TOOLS = frozenset({"search_emails", "get_email", "create_draft", "request_approval"})
PAUSED = "這封信含敏感內容，已暫停，請使用者到 Gmail 查看。"
UNREADABLE = "讀不到這封信：這裡只能讀 範例求職平台 人力銀行寄來的信。"
NO_DRAFT = "沒有建草稿：只能替 範例求職平台 人力銀行寄來的信建回信草稿。"
SEND_ONLY = "沒有送審：這裡只能送審新信（action=send）。要回 範例求職平台 的信請用 create_draft。"

Send = Callable[[dict[str, Any], str], Awaitable[str]]  # (request_approval 參數, run_id) → 給模型的結果


def _is_範例求職平台(message: dict[str, Any]) -> bool:
    """From 標頭裡每個地址都屬於 範例求職平台。只看地址：顯示名稱可以隨便寫。"""
    senders = [h["value"] for h in message["payload"]["headers"] if h["name"].lower() == "from"]
    domains = [address.rpartition("@")[2].lower() for _, address in getaddresses(senders)]
    return bool(domains) and all(d == DOMAIN or d.endswith("." + DOMAIN) for d in domains)


def _is_sensitive(email: Email, shown: str) -> bool:
    """只用在已確認是 範例求職平台 寄的信：寄件者字眼只看 From（sensitive_reason），內文提到銀行、保險公司不算（#140）。"""
    return any((sensitive_reason(email), sensitive_text_reason(email.snippet, senders=False),
                sensitive_text_reason(shown, senders=False)))


def _search(data: dict[str, Any]) -> str:
    kept, paused = [], []
    for message in data.get("messages", []):
        if not _is_範例求職平台(message):
            continue
        email = parse_message(message)
        if _is_sensitive(email, render_email(email, full=False)):
            paused.append(email.date)
        else:
            kept.append(message)
    text = FORMATTERS["search_emails"]({**data, "messages": kept})
    if not paused:
        return text
    return f"{text}\n另有 {len(paused)} 封含敏感內容，已暫停（日期：{'、'.join(paused)}），請使用者到 Gmail 查看。"


def _read(message: dict[str, Any]) -> str:
    if not _is_範例求職平台(message):
        return UNREADABLE
    email = parse_message(message)
    shown = render_email(email)
    return PAUSED if _is_sensitive(email, shown) else shown


async def _draft(inner: ToolCaller, arguments: dict[str, Any]) -> str:
    """原信要是讀得到的 範例求職平台 信才建；只建回信（收件人、主旨沿用原信），不開新信。"""
    if not arguments.get("reply_to_message_id"):
        return NO_DRAFT
    message = unwrap(await inner("get_email", {"message_id": arguments["reply_to_message_id"]}))
    if not _is_範例求職平台(message):
        return NO_DRAFT
    email = parse_message(message)
    if _is_sensitive(email, render_email(email)):
        return PAUSED
    data = unwrap(await inner("create_draft", {**arguments, "to": "", "subject": ""}))
    if not data.get("id"):
        raise RuntimeError("沒有收到草稿 ID")
    to = ", ".join(address for _, address in getaddresses([email.headers.get("from", "")]))
    return (f"已在原對話串建立回信草稿，收件人 {to}（沿用原信寄件人），沒有寄出。"
            "請使用者到 Gmail 打開這封信，檢查草稿後自己按傳送。")


def sender(store: ApprovalStore, sessionmaker: async_sessionmaker[AsyncSession], call_mail_tool: ToolCaller) -> Send:
    """Hermes 的工具呼叫只帶 run_id：對話從執行紀錄找，送審進同一個 ApprovalStore。"""
    async def send(arguments: dict[str, Any], run_id: str) -> str:
        async with sessionmaker() as s:
            conversation_id = await s.scalar(select(ChatRun.conversation_id).where(ChatRun.id == run_id))
        return await approval.request_approval(store, arguments, call_mail_tool,
                                               conversation_id=conversation_id, run_id=run_id)

    return send


def screened(inner: ToolCaller, send: Callable[[dict[str, Any]], Awaitable[str]]) -> ToolCaller:
    async def call(name: str, arguments: dict[str, Any]) -> str:
        if name == "request_approval":  # 不讀信，結果是系統寫的；送審失敗的訊息照原樣給模型
            return SEND_ONLY if arguments.get("action") != "send" else await send(arguments)
        if name == "search_emails":
            arguments = {**arguments, "query": f"from:{DOMAIN} ({arguments['query']})"}
        try:
            if name == "create_draft":
                return await _draft(inner, arguments)
            data = unwrap(await inner(name, arguments))
            return _search(data) if name == "search_emails" else _read(data)
        except Exception as exc:  # noqa: BLE001 — 原始錯誤可能帶信件內容，不給模型也不寫進紀錄
            log.warning("Hermes 工具失敗：%s（%s）", name, type(exc).__name__)
            raise RuntimeError("工具沒有完成，請稍後再試") from None

    return call


def read_tool(call_mail_tool: ToolCaller, record: Recorder, send: Send) -> ReadTool:
    """經過權限閘的查信、建草稿與送審。結果已經整理好，所以換掉 format：原本的整理失敗時會退回原始內容。"""
    rules = [replace(rule, format=str) for rule in [*RULES, *approval.RULES] if rule.name in TOOLS]
    gate = Gate(rules, [spec_from_mcp(name, None, {}) for name in TOOLS], record=record)

    async def read(call: ToolCallBlock, run_id: str) -> ToolResultBlock:
        caller = screened(call_mail_tool, lambda arguments: send(arguments, run_id))
        return await gate.run(call, allowed=TOOLS, caller=caller, purpose="hermes", run_id=run_id)

    return read
