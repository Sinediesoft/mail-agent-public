"""與供應商無關的內部對話格式（企劃書 §08、§14；決策 #17）。

區塊式、類似 Anthropic：角色只有 user／assistant，系統提示另外放；
工具結果是 user 訊息裡的區塊。各家要原樣送回的不透明資料（Anthropic 的
thinking signature、Gemini 的 thought_signature）放在區塊的 provider_data，
送回同一家時帶上，換到別家時由 `for_provider` 丟掉。

這份格式同時是 messages.content 存進資料庫的 JSON 形狀。
"""

from __future__ import annotations

import json
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ProviderData(_Model):
    """只對產生它的那一家有意義的資料。provider 是供應商名稱（anthropic、gemini…），不是 Adapter 種類。"""

    provider: str
    data: dict[str, Any]


class TextBlock(_Model):
    type: Literal["text"] = "text"
    text: str


class ImageBlock(_Model):
    type: Literal["image"] = "image"
    media_type: str  # 例如 image/png
    data: str | None = None  # base64
    url: str | None = None

    @model_validator(mode="after")
    def _one_source(self) -> ImageBlock:
        if (self.data is None) == (self.url is None):
            raise ValueError("圖片要給 data 或 url 其中一個")
        return self


class ToolCallBlock(_Model):
    type: Literal["tool_call"] = "tool_call"
    id: str
    name: str
    arguments: dict[str, Any]  # 一律是物件；OpenAI 相容端點給的 JSON 字串由 Adapter 解析
    provider_data: ProviderData | None = None


class ToolResultBlock(_Model):
    type: Literal["tool_result"] = "tool_result"
    call_id: str
    content: list[TextBlock | ImageBlock]
    is_error: bool = False


class ThinkingBlock(_Model):
    type: Literal["thinking"] = "thinking"
    text: str  # 可能是空字串（Claude 的摘要思考、redacted thinking）
    provider_data: ProviderData  # 思考一定來自某一家，換家時整塊移除


Block = Annotated[TextBlock | ImageBlock | ToolCallBlock | ToolResultBlock | ThinkingBlock, Field(discriminator="type")]

_ASSISTANT_ONLY = (ToolCallBlock, ThinkingBlock)
_USER_ONLY = (ToolResultBlock,)


class Message(_Model):
    role: Literal["user", "assistant"]
    content: list[Block]

    @model_validator(mode="after")
    def _blocks_match_role(self) -> Message:
        wrong = _USER_ONLY if self.role == "assistant" else _ASSISTANT_ONLY
        for block in self.content:
            if isinstance(block, wrong):
                raise ValueError(f"{self.role} 訊息不能有 {block.type} 區塊")
        return self

    @classmethod
    def user(cls, text: str) -> Message:
        return cls(role="user", content=[TextBlock(text=text)])

    @property
    def text(self) -> str:
        return "".join(b.text for b in self.content if isinstance(b, TextBlock))

    @property
    def tool_calls(self) -> list[ToolCallBlock]:
        return [b for b in self.content if isinstance(b, ToolCallBlock)]


class ToolSpec(_Model):
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema（type: object）


StopReason = Literal["end_turn", "tool_use", "max_tokens", "refusal", "other"]


# 思考強度（決策 #24）：Anthropic 的 output_config.effort；OpenAI 相容端點對到 reasoning_effort
Effort = Literal["low", "medium", "high", "xhigh", "max"]


class Usage(_Model):
    input_tokens: int = 0  # 不含快取命中的部分
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


class ModelResponse(_Model):
    provider: str
    model: str
    message: Message  # role 一定是 assistant
    stop_reason: StopReason
    raw_stop_reason: str | None  # 供應商原始值，除錯用
    usage: Usage


# ---- 串流事件（決策 #18）----
# 各家原始串流由 Adapter 轉成這幾種事件；最後一定是 StreamDone，帶跟 complete() 相同的 ModelResponse。


class TextDelta(_Model):
    type: Literal["text_delta"] = "text_delta"
    text: str


class ThinkingDelta(_Model):
    type: Literal["thinking_delta"] = "thinking_delta"
    text: str


class ToolCallStart(_Model):
    type: Literal["tool_call_start"] = "tool_call_start"
    id: str
    name: str


class ToolCallDelta(_Model):
    type: Literal["tool_call_delta"] = "tool_call_delta"
    id: str
    partial_json: str  # 參數 JSON 的片段，串起來才是完整 JSON；只供即時顯示


class ToolCallEnd(_Model):
    type: Literal["tool_call_end"] = "tool_call_end"
    call: ToolCallBlock  # 參數已解析成物件


class StreamDone(_Model):
    type: Literal["done"] = "done"
    response: ModelResponse


StreamEvent = Annotated[
    TextDelta | ThinkingDelta | ToolCallStart | ToolCallDelta | ToolCallEnd | StreamDone, Field(discriminator="type")
]

INVALID_ARGUMENTS_KEY = "__invalid_json_arguments__"


def parse_arguments(raw: str | None) -> dict[str, Any]:
    """把工具參數的 JSON 字串轉成物件。解析失敗時不丟例外，交給 Agent loop 回一個錯誤的工具結果。"""
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {INVALID_ARGUMENTS_KEY: raw}
    return parsed if isinstance(parsed, dict) else {INVALID_ARGUMENTS_KEY: raw}


def validate_conversation(messages: list[Message]) -> None:
    """每個工具呼叫在下一則 user 訊息都要有對應結果，結果也不能對不到呼叫。"""
    pending: set[str] = set()
    for i, message in enumerate(messages):
        if message.role == "user":
            results = {b.call_id for b in message.content if isinstance(b, ToolResultBlock)}
            if results != pending:
                missing, extra = pending - results, results - pending
                raise ValueError(f"第 {i} 則訊息的工具結果對不上：缺 {sorted(missing)}、多 {sorted(extra)}")
            pending = set()
        else:
            if pending:
                raise ValueError(f"第 {i} 則前面的工具呼叫還沒有結果")
            pending = {c.id for c in message.tool_calls}


def for_provider(messages: list[Message], provider: str) -> list[Message]:
    """要送給 provider 的版本：移除別家的思考區塊、丟掉別家的 provider_data（企劃書 §08）。"""
    out: list[Message] = []
    for message in messages:
        blocks: list[Any] = []
        for block in message.content:
            if isinstance(block, ThinkingBlock) and block.provider_data.provider != provider:
                continue
            if isinstance(block, ToolCallBlock) and block.provider_data and block.provider_data.provider != provider:
                block = block.model_copy(update={"provider_data": None})
            blocks.append(block)
        if blocks:
            out.append(message.model_copy(update={"content": blocks}))
    return out
