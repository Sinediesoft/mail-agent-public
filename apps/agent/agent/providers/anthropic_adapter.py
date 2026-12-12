"""Anthropic Messages API ↔ 內部格式（非串流與串流）。"""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from typing import Any

import anthropic

from agent.providers.base import ProviderError
from agent.providers.messages import (
    Effort,
    ImageBlock,
    Message,
    ModelResponse,
    ProviderData,
    StopReason,
    StreamDone,
    StreamEvent,
    TextBlock,
    TextDelta,
    ThinkingBlock,
    ThinkingDelta,
    ToolCallBlock,
    ToolCallDelta,
    ToolCallEnd,
    ToolCallStart,
    ToolResultBlock,
    ToolSpec,
    Usage,
    for_provider,
    parse_arguments,
    validate_conversation,
)

PROVIDER = "anthropic"
_STOP: dict[str, StopReason] = {
    "end_turn": "end_turn",
    "stop_sequence": "end_turn",
    "tool_use": "tool_use",
    "max_tokens": "max_tokens",
    "refusal": "refusal",
}
_TOOL_ID = re.compile(r"[^a-zA-Z0-9_-]")
_EPHEMERAL = {"type": "ephemeral"}  # 5 分鐘 TTL；Agent 迴圈每步間隔遠小於 5 分鐘


def _tool_id(raw: str) -> str:
    # Anthropic 只接受 [a-zA-Z0-9_-]；別家產生的 ID 換掉不合法字元（呼叫與結果用同一規則，仍能對上）
    return _TOOL_ID.sub("_", raw)[:64]


def _image(block: ImageBlock) -> dict[str, Any]:
    if block.url:
        return {"type": "image", "source": {"type": "url", "url": block.url}}
    return {"type": "image", "source": {"type": "base64", "media_type": block.media_type, "data": block.data}}


def _block_to_api(block: Any) -> dict[str, Any]:
    match block:
        case TextBlock():
            return {"type": "text", "text": block.text}
        case ImageBlock():
            return _image(block)
        case ToolCallBlock():
            return {"type": "tool_use", "id": _tool_id(block.id), "name": block.name, "input": block.arguments}
        case ToolResultBlock():
            return {
                "type": "tool_result",
                "tool_use_id": _tool_id(block.call_id),
                "content": [_block_to_api(b) for b in block.content] or "",
                "is_error": block.is_error,
            }
        case ThinkingBlock():
            data = block.provider_data.data
            if "redacted" in data:
                return {"type": "redacted_thinking", "data": data["redacted"]}
            return {"type": "thinking", "thinking": block.text, "signature": data["signature"]}
    raise TypeError(f"不支援的區塊：{block!r}")


def to_request(
    system: str, messages: list[Message], tools: list[ToolSpec] | None, effort: Effort | None = None
) -> dict[str, Any]:
    """提示快取（決策 #34）：系統提示最後一塊放一個明確斷點（快取 tools＋system），
    再加頂層自動快取，讓斷點跟著對話尾端往後移；Agent 迴圈每一步只付新增部分的全價。
    前綴不到 512 token 時 API 會自動略過，不會報錯。"""
    validate_conversation(messages)
    request: dict[str, Any] = {
        "cache_control": _EPHEMERAL,
        "messages": [
            {"role": m.role, "content": [_block_to_api(b) for b in m.content]} for m in for_provider(messages, PROVIDER)
        ],
    }
    if system:
        request["system"] = [{"type": "text", "text": system, "cache_control": _EPHEMERAL}]
    if tools:
        request["tools"] = [{"name": t.name, "description": t.description, "input_schema": t.parameters} for t in tools]
    if effort:
        request["output_config"] = {"effort": effort}
        # 5.x 模型預設不回傳思考文字（display 是 omitted）；要摘要才看得到。只影響顯示，不影響計費（P4 前端顯示思考）
        request["thinking"] = {"type": "adaptive", "display": "summarized"}
    return request


def _block_from_api(raw: dict[str, Any]) -> Any:
    match raw["type"]:
        case "text":
            return TextBlock(text=raw["text"])
        case "tool_use":
            return ToolCallBlock(id=raw["id"], name=raw["name"], arguments=raw["input"])
        case "thinking":
            return ThinkingBlock(
                text=raw.get("thinking") or "",
                provider_data=ProviderData(provider=PROVIDER, data={"signature": raw["signature"]}),
            )
        case "redacted_thinking":
            return ThinkingBlock(text="", provider_data=ProviderData(provider=PROVIDER, data={"redacted": raw["data"]}))
    return None  # 伺服器端工具等目前用不到的區塊，略過


def from_response(raw: dict[str, Any]) -> ModelResponse:
    blocks = [b for b in (_block_from_api(r) for r in raw["content"]) if b is not None]
    usage = raw.get("usage") or {}
    return ModelResponse(
        provider=PROVIDER,
        model=raw["model"],
        message=Message(role="assistant", content=blocks),
        stop_reason=_STOP.get(raw.get("stop_reason") or "", "other"),
        raw_stop_reason=raw.get("stop_reason"),
        usage=Usage(
            input_tokens=usage.get("input_tokens") or 0,
            output_tokens=usage.get("output_tokens") or 0,
            cache_read_tokens=usage.get("cache_read_input_tokens") or 0,
            cache_write_tokens=usage.get("cache_creation_input_tokens") or 0,
        ),
    )


class StreamAccumulator:
    """把 Messages API 的串流事件轉成內部事件，同時拼回非串流的 message，最後交給 from_response。"""

    def __init__(self) -> None:
        self._message: dict[str, Any] = {}
        self._blocks: dict[int, dict[str, Any]] = {}
        self._partial_json: dict[int, str] = {}

    def feed(self, event: dict[str, Any]) -> list[StreamEvent]:
        match event["type"]:
            case "message_start":
                self._message = dict(event["message"])
                self._message["usage"] = dict(self._message.get("usage") or {})
            case "content_block_start":
                index, block = event["index"], dict(event["content_block"])
                self._blocks[index] = block
                if block["type"] == "tool_use":
                    self._partial_json[index] = ""
                    return [ToolCallStart(id=block["id"], name=block["name"])]
                if block["type"] == "text" and block.get("text"):
                    return [TextDelta(text=block["text"])]
            case "content_block_delta":
                return self._delta(event["index"], event["delta"])
            case "content_block_stop":
                index = event["index"]
                block = self._blocks[index]
                if block["type"] == "tool_use":
                    block["input"] = parse_arguments(self._partial_json.pop(index))
                    return [ToolCallEnd(call=_block_from_api(block))]
            case "message_delta":
                self._message.update({k: v for k, v in event["delta"].items() if v is not None})
                self._message["usage"].update({k: v for k, v in (event.get("usage") or {}).items() if v is not None})
            case "error":
                error = event.get("error") or {}
                raise ProviderError(PROVIDER, f"串流中斷：{error.get('type')}: {error.get('message')}")
        return []  # ping、message_stop 等不用轉出

    def _delta(self, index: int, delta: dict[str, Any]) -> list[StreamEvent]:
        block = self._blocks[index]
        match delta["type"]:
            case "text_delta":
                block["text"] = block.get("text", "") + delta["text"]
                return [TextDelta(text=delta["text"])] if delta["text"] else []
            case "thinking_delta":
                block["thinking"] = block.get("thinking", "") + delta["thinking"]
                return [ThinkingDelta(text=delta["thinking"])] if delta["thinking"] else []
            case "signature_delta":
                block["signature"] = block.get("signature", "") + delta["signature"]
            case "input_json_delta":
                self._partial_json[index] += delta["partial_json"]
                if delta["partial_json"]:
                    return [ToolCallDelta(id=block["id"], partial_json=delta["partial_json"])]
        return []

    def finish(self) -> StreamDone:
        if not self._message:
            raise ProviderError(PROVIDER, "串流沒有 message_start 就結束了")
        raw = {**self._message, "content": [self._blocks[i] for i in sorted(self._blocks)]}
        return StreamDone(response=from_response(raw))


class AnthropicAdapter:
    provider = PROVIDER

    def __init__(self, api_key: str) -> None:
        # 明確指定 base_url，不吃環境變數 ANTHROPIC_BASE_URL
        self._client = anthropic.AsyncAnthropic(api_key=api_key, base_url="https://api.anthropic.com")

    async def complete(
        self,
        *,
        model: str,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        max_tokens: int = 1024,
        effort: Effort | None = None,
    ) -> ModelResponse:
        try:
            response = await self._client.messages.create(
                model=model, max_tokens=max_tokens, **to_request(system, messages, tools, effort)
            )
        except anthropic.APIStatusError as exc:
            raise ProviderError(PROVIDER, str(exc.message), status=exc.status_code) from exc
        except anthropic.APIConnectionError as exc:
            raise ProviderError(PROVIDER, f"連線失敗：{exc}") from exc
        return from_response(response.model_dump(mode="json"))

    async def stream(
        self,
        *,
        model: str,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        max_tokens: int = 1024,
        effort: Effort | None = None,
    ) -> AsyncIterator[StreamEvent]:
        accumulator = StreamAccumulator()
        try:
            events = await self._client.messages.create(
                model=model, max_tokens=max_tokens, stream=True, **to_request(system, messages, tools, effort)
            )
            async for event in events:
                for out in accumulator.feed(event.model_dump(mode="json")):
                    yield out
        except anthropic.APIStatusError as exc:
            raise ProviderError(PROVIDER, str(exc.message), status=exc.status_code) from exc
        except anthropic.APIConnectionError as exc:
            raise ProviderError(PROVIDER, f"連線失敗：{exc}") from exc
        except anthropic.APIError as exc:  # 串流途中的 error 事件
            raise ProviderError(PROVIDER, f"串流中斷：{exc}") from exc
        yield accumulator.finish()
