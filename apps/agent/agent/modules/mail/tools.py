"""郵件模組在權限閘登記的工具：等級、參數檢查、結果整理（企劃書 §05、決策 #27、#31）。

工具本身由 n8n workflow B 定義（schema 從 list_tools 取得），這裡只決定「能不能用、怎麼檢查、怎麼給模型看」。
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta
from functools import partial
from typing import Any

from agent.core.gate import InvalidArguments, Level, ToolRule
from agent.modules.mail.formatting import format_result

_GMAIL_ID = re.compile(r"[0-9a-f]{8,32}")
LABEL_PREFIX = "AI/"
_LABEL = re.compile(r"AI/[^/\x00-\x1f]{1,30}")
_EMAIL = re.compile(r"[^@\s<>,]+@[^@\s<>,]+\.[^@\s<>,]+")


def gmail_id(args: Mapping[str, Any], key: str, *, optional: bool = False) -> None:
    value = args.get(key, "")
    if optional and value == "":
        return
    if not isinstance(value, str) or not _GMAIL_ID.fullmatch(value):
        raise InvalidArguments(f"{key} 必須是 Gmail 的 ID（16 碼左右的英數字），收到 {value!r}")


def _text(args: Mapping[str, Any], key: str, limit: int, *, required: bool = True) -> str:
    value = args.get(key, "")
    if not isinstance(value, str):
        raise InvalidArguments(f"{key} 必須是字串")
    if required and not value.strip():
        raise InvalidArguments(f"{key} 不能是空的")
    if len(value) > limit:
        raise InvalidArguments(f"{key} 最多 {limit} 字")
    return value


def _time(args: Mapping[str, Any], key: str) -> datetime:
    value = args.get(key)
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        raise InvalidArguments(f"{key} 必須是 RFC 3339 時間，例如 2026-12-08T09:00:00+08:00，收到 {value!r}") from None
    if parsed.tzinfo is None:
        raise InvalidArguments(f"{key} 要帶時區，例如 +08:00")
    return parsed


def _range(args: Mapping[str, Any], start: str, end: str, max_span: timedelta) -> None:
    a, b = _time(args, start), _time(args, end)
    if b <= a:
        raise InvalidArguments(f"{end} 必須晚於 {start}")
    if b - a > max_span:
        raise InvalidArguments(f"時間範圍最多 {max_span.days or max_span.seconds // 3600} {'天' if max_span.days else '小時'}")


def check_search(args: Mapping[str, Any]) -> None:
    _text(args, "query", 500)
    n = args.get("max_results")
    if isinstance(n, bool) or not isinstance(n, (int, float)) or n != int(n) or not 1 <= n <= 20:
        raise InvalidArguments("max_results 必須是 1～20 的整數")
    _text(args, "page_token", 200, required=False)


def check_labels(args: Mapping[str, Any]) -> None:
    gmail_id(args, "message_id")
    labels = args.get("labels")
    if not isinstance(labels, list) or not 1 <= len(labels) <= 5:
        raise InvalidArguments("labels 必須是 1～5 個標籤名稱的陣列")
    for name in labels:
        if not isinstance(name, str) or not _LABEL.fullmatch(name):
            raise InvalidArguments(f"只能貼 {LABEL_PREFIX} 開頭、一層、30 字以內的標籤，例如 AI/待辦；收到 {name!r}")


def check_draft(args: Mapping[str, Any]) -> None:
    gmail_id(args, "reply_to_message_id", optional=True)
    _text(args, "body", 20_000)
    if args.get("reply_to_message_id"):
        if args.get("to") or args.get("subject"):
            raise InvalidArguments("回信的收件人與主旨會沿用原信，to 與 subject 請給空字串")
        return
    to = _text(args, "to", 500)
    for address in to.split(","):
        if not _EMAIL.search(address):
            raise InvalidArguments(f"收件人格式不對：{address.strip()!r}")
    _text(args, "subject", 200)


def check_reminder(args: Mapping[str, Any]) -> None:
    _text(args, "title", 100)
    _text(args, "description", 2000, required=False)
    _range(args, "start", "end", timedelta(hours=24))


def _rule(name: str, level: Level, validate: Callable[[Mapping[str, Any]], None], **extra: Any) -> ToolRule:
    return ToolRule(name, level, validate, partial(format_result, name), **extra)


RULES: list[ToolRule] = [
    _rule("search_emails", Level.READ, check_search),
    _rule("get_email", Level.READ, partial(gmail_id, key="message_id")),
    _rule("get_thread", Level.READ, partial(gmail_id, key="thread_id")),
    _rule("calendar_freebusy", Level.READ, partial(_range, start="time_min", end="time_max", max_span=timedelta(days=62))),
    _rule("list_events", Level.READ, partial(_range, start="time_min", end="time_max", max_span=timedelta(days=62))),
    # n8n 的 $fromAI 不支援 array 型別，端點給的 schema 沒有型別，這裡補上
    _rule("add_labels", Level.REVERSIBLE, check_labels,
          schema_patch={"labels": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 5}}),
    _rule("archive", Level.REVERSIBLE, partial(gmail_id, key="message_id")),
    _rule("create_draft", Level.REVERSIBLE, check_draft),
    _rule("create_reminder", Level.REVERSIBLE, check_reminder),
]

# 用途白名單（決策 #31）：自動判讀只讀信與貼標籤（企劃書 P3 完成標準）
TRIAGE_TOOLS = frozenset({"search_emails", "get_email", "get_thread", "add_labels"})
CHAT_TOOLS = frozenset(rule.name for rule in RULES)
