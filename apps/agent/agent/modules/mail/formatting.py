"""把 mail-tools 回傳的 Gmail／Calendar API 原始 JSON 整理成給模型看的精簡文字（決策 #26、#27）。

- 解 MIME：Gmail 已解開傳輸編碼，`body.data` 是 base64url 的原始位元組，依各區塊的 charset 解碼
- 優先用 text/plain；只有 HTML 時轉成純文字，連結保留網域（判斷可疑連結用）
- 本文截斷到字數上限
- 信件與行事曆內容一律包在 `<untrusted_email>`／`<untrusted_calendar>` 裡，
  內容裡若出現這些標記會被改寫，避免假造結束標記跳出資料區
"""

from __future__ import annotations

import base64
import html as htmllib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email.message import Message as MimeHeader
from email.utils import getaddresses, parsedate_to_datetime
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urlsplit

from agent.core.untrusted import neutralize, truncate, wrap_tool_result

TPE = timezone(timedelta(hours=8))
BODY_LIMIT = 4000

SYSTEM_LABELS = {
    "INBOX": "收件匣", "UNREAD": "未讀", "STARRED": "已加星號", "IMPORTANT": "重要", "SENT": "寄件備份",
    "DRAFT": "草稿", "SPAM": "垃圾郵件", "TRASH": "垃圾桶",
    "CATEGORY_PERSONAL": "主要", "CATEGORY_SOCIAL": "社交", "CATEGORY_PROMOTIONS": "促銷",
    "CATEGORY_UPDATES": "最新快訊", "CATEGORY_FORUMS": "論壇",
}


def unwrap(text: str) -> Any:
    """n8n 把工具結果包成 item 陣列；只有一個 item 時取出來。"""
    data = json.loads(text)
    if isinstance(data, list) and len(data) == 1:
        return data[0]
    return data


# ---------- HTML 轉文字 ----------

_BLOCK = {"p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table", "section", "article",
          "header", "footer", "blockquote", "hr", "ul", "ol", "center"}
_SKIP = {"script", "style", "head", "title", "noscript", "template"}


class _HtmlText(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.skip = 0
        self.href: str | None = None
        self.link_text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _SKIP:
            self.skip += 1
        elif tag in _BLOCK:
            self.out.append("\n")
        elif tag in ("td", "th"):
            self.out.append(" ")
        elif tag == "a":
            self.href = dict(attrs).get("href") or ""
            self.link_text = []
        elif tag == "img":
            alt = (dict(attrs).get("alt") or "").strip()
            if alt and not self.skip:
                self.out.append(f"[圖：{alt}]")

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP:
            self.skip = max(0, self.skip - 1)
        elif tag in _BLOCK:
            self.out.append("\n")
        elif tag == "a" and self.href is not None:
            text = "".join(self.link_text).strip()
            host = urlsplit(self.href).hostname if self.href.startswith(("http://", "https://")) else None
            if host and host not in text:
                self.out.append(f"〔{host}〕")
            self.href = None

    def handle_data(self, data: str) -> None:
        if self.skip:
            return
        self.out.append(data)
        if self.href is not None:
            self.link_text.append(data)


def html_to_text(html: str) -> str:
    parser = _HtmlText()
    parser.feed(html)
    parser.close()
    return tidy("".join(parser.out))


def tidy(text: str) -> str:
    text = text.replace("\r\n", "\n").replace(" ", " ").replace("​", "").replace("‌", "")
    lines = [re.sub(r"[ \t\f\v]+", " ", line).strip() for line in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


# ---------- 解析 Gmail 信件 ----------

@dataclass
class Attachment:
    filename: str
    mime_type: str
    size: int


@dataclass
class Email:
    id: str
    thread_id: str
    labels: list[str]
    headers: dict[str, str]
    snippet: str = ""
    body: str = ""
    attachments: list[Attachment] = field(default_factory=list)

    @property
    def date(self) -> str:
        return format_date(self.headers.get("date", ""))


def _headers(part: dict[str, Any]) -> dict[str, str]:
    return {h["name"].lower(): h["value"] for h in part.get("headers", [])}


def _charset(part: dict[str, Any]) -> str:
    header = MimeHeader()
    header["Content-Type"] = _headers(part).get("content-type", part.get("mimeType", "text/plain"))
    return header.get_content_charset() or "utf-8"


def _decode(part: dict[str, Any]) -> str:
    data = part.get("body", {}).get("data")
    if not data:
        return ""
    raw = base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))
    charset = _charset(part)
    if charset.lower() in ("big5", "big5-hkscs"):
        charset = "cp950"  # 台灣信件常把 cp950 標成 big5
    try:
        return raw.decode(charset, errors="replace")
    except LookupError:
        return raw.decode("utf-8", errors="replace")


def _walk(part: dict[str, Any], plain: list[str], html: list[str], attachments: list[Attachment]) -> None:
    mime = part.get("mimeType", "")
    if part.get("filename"):
        attachments.append(Attachment(part["filename"], mime, int(part.get("body", {}).get("size", 0))))
    elif mime == "text/plain":
        plain.append(_decode(part))
    elif mime == "text/html":
        html.append(_decode(part))
    for child in part.get("parts", []):
        _walk(child, plain, html, attachments)


def parse_message(msg: dict[str, Any]) -> Email:
    payload = msg.get("payload", {})
    plain: list[str] = []
    html: list[str] = []
    attachments: list[Attachment] = []
    _walk(payload, plain, html, attachments)
    if any(p.strip() for p in plain):
        body = tidy("\n\n".join(plain))
    else:
        body = "\n\n".join(html_to_text(h) for h in html)
    return Email(
        id=msg.get("id", ""),
        thread_id=msg.get("threadId", ""),
        labels=msg.get("labelIds", []),
        headers=_headers(payload),
        snippet=htmllib.unescape(msg.get("snippet", "")),
        body=body,
        attachments=attachments,
    )


def format_date(value: str) -> str:
    try:
        return parsedate_to_datetime(value).astimezone(TPE).strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError, IndexError):
        return value


def _labels(ids: list[str]) -> str:
    names = [SYSTEM_LABELS[i] for i in ids if i in SYSTEM_LABELS]
    others = sum(1 for i in ids if i not in SYSTEM_LABELS)
    if others:
        names.append(f"另有自訂標籤 {others} 個")
    return "、".join(names)


def _size(n: int) -> str:
    return f"{n / 1024 / 1024:.1f} MB" if n >= 1024 * 1024 else f"{max(1, round(n / 1024))} KB"


def render_email(email: Email, *, body_limit: int = BODY_LIMIT, full: bool = True) -> str:
    h = email.headers
    lines = [f"寄件人：{h.get('from', '')}"]
    if h.get("reply-to"):
        lines.append(f"回覆地址：{h['reply-to']}")
    lines.append(f"收件人：{h.get('to', '')}")
    if h.get("cc"):
        lines.append(f"副本：{h['cc']}")
    lines += [f"日期：{email.date}", f"主旨：{h.get('subject', '')}"]
    if email.labels:
        lines.append(f"標籤：{_labels(email.labels)}")
    if h.get("list-unsubscribe"):
        lines.append("退訂連結：有（List-Unsubscribe）")
    if email.attachments:
        lines.append("附件：" + "、".join(f"{a.filename}（{a.mime_type}，{_size(a.size)}）" for a in email.attachments))
    content = truncate(email.body, body_limit) if full else f"摘要：{email.snippet}"
    text = neutralize("\n".join(lines) + "\n\n" + content)
    return f'<untrusted_email id="{email.id}" thread_id="{email.thread_id}">\n{text}\n</untrusted_email>'


# ---------- 各工具 ----------

def _event_time(t: dict[str, Any]) -> str:
    if "dateTime" in t:
        return datetime.fromisoformat(t["dateTime"]).astimezone(TPE).strftime("%Y-%m-%d %H:%M")
    return f"{t.get('date', '')}（全天）"


def _fmt_search(data: dict[str, Any]) -> str:
    messages = data.get("messages", [])
    if not messages:
        return "沒有符合的信件。"
    parts = [f"找到 {len(messages)} 封（只列標頭與摘要，要看全文用 get_email）："]
    parts += [render_email(parse_message(m), full=False) for m in messages]
    if token := data.get("next_page_token"):
        parts.append(f"還有更多符合的信：用同樣的 query 再呼叫一次，page_token 填 {token}")
    return "\n".join(parts)


def _fmt_thread(data: dict[str, Any]) -> str:
    messages = data.get("messages", [])
    budget = max(800, BODY_LIMIT * 2 // max(1, len(messages)))
    parts = [f"對話串 {data.get('id', '')}，共 {len(messages)} 封（舊到新）："]
    parts += [render_email(parse_message(m), body_limit=budget) for m in messages]
    return "\n".join(parts)


def _fmt_freebusy(data: dict[str, Any]) -> str:
    busy = data.get("calendars", {}).get("primary", {}).get("busy", [])
    if not busy:
        return "這段時間沒有忙碌時段。"
    return "忙碌時段：\n" + "\n".join(
        f"- {_event_time({'dateTime': b['start']})} ～ {_event_time({'dateTime': b['end']})}" for b in busy
    )


def _fmt_events(data: dict[str, Any]) -> str:
    items = data.get("items", [])
    if not items:
        return "這段時間沒有事件。"
    lines = []
    for e in items:
        line = f"- {_event_time(e.get('start', {}))} ～ {_event_time(e.get('end', {}))}｜{e.get('summary', '（無標題）')}"
        if e.get("location"):
            line += f"｜地點：{e['location']}"
        if e.get("organizer", {}).get("self") is False:
            line += f"｜發起人：{e['organizer'].get('email', '')}"
        lines.append(line)
    return f"<untrusted_calendar>\n{neutralize(chr(10).join(lines))}\n</untrusted_calendar>"


def _fmt_labels(data: dict[str, Any]) -> str:
    return f"已更新信件 {data.get('id', '')} 的標籤：{_labels(data.get('labelIds', []))}"


def _fmt_draft(data: dict[str, Any]) -> str:
    message = data.get("message", {})
    return f"已建立草稿 {data.get('id', '')}（信件 {message.get('id', '')}，對話串 {message.get('threadId', '')}），尚未寄出。"


def _fmt_reminder(data: dict[str, Any]) -> str:
    return (f"已建立提醒「{neutralize(data.get('summary', ''))}」："
            f"{_event_time(data.get('start', {}))} ～ {_event_time(data.get('end', {}))}（事件 {data.get('id', '')}）")


FORMATTERS = {
    "search_emails": _fmt_search,
    "get_email": lambda d: render_email(parse_message(d)),
    "get_thread": _fmt_thread,
    "add_labels": _fmt_labels,
    "archive": lambda d: f"已封存信件 {d.get('id', '')}（移出收件匣）。",
    "create_draft": _fmt_draft,
    "calendar_freebusy": _fmt_freebusy,
    "list_events": _fmt_events,
    "create_reminder": _fmt_reminder,
}


_SENDER = re.compile(r'^<untrusted_email id="[^"]*" thread_id="[^"]*">\n寄件人：(.*)$', re.M)


def senders(tool: str, text: str) -> list[str]:
    """讀了全文的信（get_email、get_thread）的寄件人 email，給長期記憶依寄件人附上（決策 #83）。
    只看標記後的第一行：信的內文改不到這裡（假的 <untrusted_email> 已被 neutralize）。"""
    if tool not in ("get_email", "get_thread"):
        return []
    out: list[str] = []
    for value in _SENDER.findall(text):
        for _, address in getaddresses([value]):
            address = address.strip().lower()
            if "@" in address and address not in out:
                out.append(address)
    return out


def format_result(tool: str, text: str) -> str:
    """把工具的原始文字結果轉成給模型看的文字；沒有對應整理方式的工具只截斷並標成不可信。"""
    formatter = FORMATTERS.get(tool)
    if formatter is not None:
        try:
            return formatter(unwrap(text))
        except (ValueError, KeyError, TypeError, AttributeError):
            pass
    return wrap_tool_result(tool, text)
