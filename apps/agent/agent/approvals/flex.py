"""LINE Flex Message 的 Pydantic 模型與送審卡片產生器。

只定義專案用到的元件；欄位名稱照 LINE 的 camelCase（用 alias），輸出時一律
`model_dump(by_alias=True, exclude_none=True)`，避免送出 null 欄位被 LINE 拒絕。
長度上限取自 LINE Messaging API 文件，超過就在 Python 端先擋下。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, Literal
from urllib.parse import parse_qs, urlencode

from pydantic import BaseModel, ConfigDict, Field

Spacing = Literal["none", "xs", "sm", "md", "lg", "xl", "xxl"]


class _Flex(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    def to_line(self) -> dict[str, Any]:
        return self.model_dump(by_alias=True, exclude_none=True)


class PostbackAction(_Flex):
    type: Literal["postback"] = "postback"
    label: str = Field(max_length=40)
    data: str = Field(max_length=300)
    display_text: str | None = Field(default=None, alias="displayText", max_length=300)


class Text(_Flex):
    type: Literal["text"] = "text"
    text: str = Field(min_length=1)
    size: str | None = None
    weight: Literal["regular", "bold"] | None = None
    color: str | None = None
    wrap: bool | None = None
    max_lines: int | None = Field(default=None, alias="maxLines")
    margin: Spacing | None = None


class Separator(_Flex):
    type: Literal["separator"] = "separator"
    margin: Spacing | None = None


class Button(_Flex):
    type: Literal["button"] = "button"
    action: PostbackAction
    style: Literal["primary", "secondary", "link"] | None = None
    height: Literal["sm", "md"] | None = None
    color: str | None = None


Component = Annotated["Text | Separator | Button | Box", Field(discriminator="type")]


class Box(_Flex):
    type: Literal["box"] = "box"
    layout: Literal["vertical", "horizontal", "baseline"]
    contents: list[Component]
    spacing: Spacing | None = None
    margin: Spacing | None = None
    padding_all: str | None = Field(default=None, alias="paddingAll")


Box.model_rebuild()


class Bubble(_Flex):
    type: Literal["bubble"] = "bubble"
    header: Box | None = None
    body: Box
    footer: Box | None = None


class FlexMessage(_Flex):
    type: Literal["flex"] = "flex"
    alt_text: str = Field(alias="altText", min_length=1, max_length=400)
    contents: Bubble


# ---- 送審卡片（#149、#150）----

ApprovalAct = Literal["approve", "reject"]
ACTS: tuple[ApprovalAct, ...] = ("approve", "reject")
# 一張 bubble 的 JSON 上限 30 KB；中文一字 3 bytes，留空間給其他欄位
CARD_BODY_CHARS = 3000
CUT = "\n\n（後面還有 {n} 字，請到網頁看完整內容再核准）"


def postback_data(act: ApprovalAct, approval_id: int, nonce: str) -> str:
    """按鈕的 postback data：act、id、一次性 nonce（企劃書 §10 第 6 步）。"""
    return urlencode({"act": act, "id": approval_id, "nonce": nonce})


def parse_postback(data: str) -> tuple[ApprovalAct, int, str] | None:
    """postback data → (act, id, nonce)；不是送審按鈕就回 None。"""
    q = parse_qs(data, strict_parsing=False)
    act, raw_id, nonce = (q.get(k, [""])[0] for k in ("act", "id", "nonce"))
    if act not in ACTS or not raw_id.isdigit() or not nonce:
        return None
    return act, int(raw_id), nonce  # type: ignore[return-value]


def _body(text: str) -> str:
    if len(text) <= CARD_BODY_CHARS:
        return text
    return text[:CARD_BODY_CHARS].rstrip() + CUT.format(n=len(text) - CARD_BODY_CHARS)


def approval_card(approval_id: int, nonce: str, action: str, payload: Mapping[str, Any]) -> FlexMessage:
    """一筆待核准的信：收件人放最上面（#120），本文完整列出（#150），按一下就寄。"""
    reply = action == "reply"
    to = payload.get("to_display") if reply else ", ".join(payload.get("to", []))
    title = f"📩 需要你核准的回信 #{approval_id}" if reply else f"📨 需要你核准的新信 #{approval_id}"
    lines: list[Text | Separator] = [Text(text=f"收件人：{to}", size="sm", weight="bold", wrap=True)]
    if cc := payload.get("cc"):
        lines.append(Text(text=f"副本：{', '.join(cc)}", size="sm", wrap=True))
    lines += [
        Text(text=f"主旨：{payload['subject']}", size="sm", wrap=True),
        Separator(margin="md"),
        Text(text=_body(payload["body"]), size="sm", wrap=True, margin="md"),
        Text(text="24 小時內沒按就過期，不會寄出。", size="xxs", color="#888888", wrap=True, margin="md"),
    ]

    def button(label: str, act: ApprovalAct, style: Literal["primary", "secondary"]) -> Button:
        return Button(style=style, height="sm",
                      action=PostbackAction(label=label, data=postback_data(act, approval_id, nonce),
                                            display_text=f"{label} #{approval_id}"))

    return FlexMessage(
        alt_text=f"需要你核准：寄給 {to}，主旨「{payload['subject']}」"[:400],
        contents=Bubble(
            header=Box(layout="vertical", contents=[Text(text=title, weight="bold", size="sm", color="#1DB446")]),
            body=Box(layout="vertical", spacing="sm", contents=lines),
            footer=Box(layout="horizontal", spacing="sm",
                       contents=[button("✅ 核准寄出", "approve", "primary"), button("🙅 不寄", "reject", "secondary")]),
        ),
    )
