"""OpenAI Chat Completions 相容端點 ↔ 內部格式（非串流與串流）。

同一個 Adapter 接 Gemini、Ollama、OpenAI、OpenRouter…，只差 base_url、金鑰與供應商名稱。
各家怪癖見 docs/provider-formats.md。
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import openai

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

# 思考內容不是 OpenAI 標準欄位：Ollama 用 reasoning，vLLM／DeepSeek 用 reasoning_content
_REASONING_KEYS = ("reasoning", "reasoning_content")


def _reasoning(obj: dict[str, Any]) -> str:
    return next((obj[k] for k in _REASONING_KEYS if obj.get(k)), "")


_STOP: dict[str, StopReason] = {"stop": "end_turn", "length": "max_tokens", "content_filter": "refusal"}
# Gemini 3 要求歷史裡每個工具呼叫都帶 thought_signature；別家模型產生的呼叫沒有，官方文件指定用這個替代值
# https://ai.google.dev/gemini-api/docs/generate-content/thought-signatures
GEMINI_DUMMY_SIGNATURE = "skip_thought_signature_validator"


def _image_url(block: ImageBlock) -> str:
    return block.url or f"data:{block.media_type};base64,{block.data}"


def _user_content(blocks: list[TextBlock | ImageBlock]) -> str | list[dict[str, Any]]:
    if all(isinstance(b, TextBlock) for b in blocks):
        return "".join(b.text for b in blocks)  # 純文字用字串，Ollama 等小型實作相容性最好
    return [
        {"type": "text", "text": b.text} if isinstance(b, TextBlock) else {"type": "image_url", "image_url": {"url": _image_url(b)}}
        for b in blocks
    ]


def _tool_result_text(block: ToolResultBlock) -> str:
    # tool 角色只收文字；圖片先用說明文字代替
    return "\n".join(b.text if isinstance(b, TextBlock) else f"[圖片 {b.media_type}]" for b in block.content)


def _messages_to_api(provider: str, system: str, messages: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [{"role": "system", "content": system}]
    for message in messages:
        if message.role == "assistant":
            text = "".join(b.text for b in message.content if isinstance(b, TextBlock))
            entry: dict[str, Any] = {"role": "assistant", "content": text or None}
            calls = []
            for call in message.tool_calls:
                api_call: dict[str, Any] = {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": json.dumps(call.arguments, ensure_ascii=False)},
                }
                if call.provider_data:  # 例如 Gemini 的 extra_content.google.thought_signature，原樣送回
                    api_call.update(call.provider_data.data)
                elif provider == "gemini":
                    api_call["extra_content"] = {"google": {"thought_signature": GEMINI_DUMMY_SIGNATURE}}
                calls.append(api_call)
            if calls:
                entry["tool_calls"] = calls
            out.append(entry)  # 同一家的思考區塊：Chat Completions 沒有對應欄位，不送
            continue
        # user：工具結果拆成緊接在 assistant 後面的 tool 訊息，其餘內容再組一則 user 訊息
        rest: list[TextBlock | ImageBlock] = []
        for block in message.content:
            if isinstance(block, ToolResultBlock):
                content = _tool_result_text(block)
                if block.is_error:
                    content = f"[工具執行失敗] {content}"
                out.append({"role": "tool", "tool_call_id": block.call_id, "content": content})
            else:
                rest.append(block)
        if rest:
            out.append({"role": "user", "content": _user_content(rest)})
    return out


# Gemini 的 reasoning_effort 只到 high（實測 low 幾乎不思考）；Ollama 思考型模型一定會思考，不傳
_GEMINI_EFFORT: dict[str, str] = {"low": "low", "medium": "medium", "high": "high", "xhigh": "high", "max": "high"}


def to_request(
    provider: str,
    system: str,
    messages: list[Message],
    tools: list[ToolSpec] | None,
    effort: Effort | None = None,
) -> dict[str, Any]:
    validate_conversation(messages)
    request: dict[str, Any] = {"messages": _messages_to_api(provider, system, for_provider(messages, provider))}
    if tools:
        request["tools"] = [
            {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
            for t in tools
        ]
    if effort and provider == "gemini":
        request["reasoning_effort"] = _GEMINI_EFFORT[effort]
    return request


# 工具呼叫物件裡，OpenAI 標準以外、需要原樣送回的欄位
_KNOWN_CALL_KEYS = {"id", "type", "function", "index"}


def from_response(provider: str, raw: dict[str, Any]) -> ModelResponse:
    choice = raw["choices"][0]
    message = choice.get("message") or {}
    blocks: list[Any] = []
    if reasoning := _reasoning(message):
        # 只為了顯示與記錄；Chat Completions 沒有送回思考的欄位，Qwen 也建議歷史裡不要放思考
        blocks.append(ThinkingBlock(text=reasoning, provider_data=ProviderData(provider=provider, data={})))
    if message.get("content"):  # Gemini 會省略 content、Ollama 給空字串，一律視為沒有文字
        blocks.append(TextBlock(text=message["content"]))
    for call in message.get("tool_calls") or []:
        extra = {k: v for k, v in call.items() if k not in _KNOWN_CALL_KEYS and v is not None}
        blocks.append(
            ToolCallBlock(
                id=call["id"],
                name=call["function"]["name"],
                arguments=parse_arguments(call["function"].get("arguments")),
                provider_data=ProviderData(provider=provider, data=extra) if extra else None,
            )
        )
    finish = choice.get("finish_reason")
    # 不信任 finish_reason（Gemini 串流有工具呼叫也回 stop），以有沒有工具呼叫為準
    stop: StopReason = "tool_use" if any(isinstance(b, ToolCallBlock) for b in blocks) else _STOP.get(finish or "", "other")
    usage = raw.get("usage") or {}
    prompt = usage.get("prompt_tokens") or 0
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    # Gemini 的 completion_tokens 不含思考，但思考照輸出價計費；思考只出現在 total_tokens 裡
    output = max(usage.get("completion_tokens") or 0, (usage.get("total_tokens") or 0) - prompt)
    return ModelResponse(
        provider=provider,
        model=raw.get("model") or "",
        message=Message(role="assistant", content=blocks),
        stop_reason=stop,
        raw_stop_reason=finish,
        usage=Usage(
            input_tokens=prompt - cached,
            output_tokens=output,
            cache_read_tokens=cached,
        ),
    )


class StreamAccumulator:
    """把 chat.completion.chunk 轉成內部事件，同時拼回非串流的回應，最後交給 from_response。"""

    def __init__(self, provider: str) -> None:
        self._provider = provider
        self._model = ""
        self._text = ""
        self._reasoning = ""
        self._calls: dict[Any, dict[str, Any]] = {}  # 依出現順序；key 見 _call_key
        self._finish: str | None = None
        self._usage: dict[str, Any] = {}

    @staticmethod
    def _call_key(call: dict[str, Any]) -> Any:
        # 標準做法：第一個片段帶 id、後續片段只帶 index。Gemini 不給 index，但每個呼叫一次送完，改用 id
        return ("index", call["index"]) if call.get("index") is not None else ("id", call.get("id"))

    def feed(self, chunk: dict[str, Any]) -> list[StreamEvent]:
        self._model = chunk.get("model") or self._model
        if chunk.get("usage"):  # Gemini 每個 chunk 都帶累計用量；OpenAI／Ollama 只在最後一個 choices 為空的 chunk
            self._usage = chunk["usage"]
        out: list[StreamEvent] = []
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            if reasoning := _reasoning(delta):
                self._reasoning += reasoning
                out.append(ThinkingDelta(text=reasoning))
            if delta.get("content"):
                self._text += delta["content"]
                out.append(TextDelta(text=delta["content"]))
            for call in delta.get("tool_calls") or []:
                out.extend(self._call_delta(call))
            if choice.get("finish_reason"):
                self._finish = choice["finish_reason"]
        return out

    def _call_delta(self, call: dict[str, Any]) -> list[StreamEvent]:
        key = self._call_key(call)
        fn = call.get("function") or {}
        out: list[StreamEvent] = []
        entry = self._calls.get(key)
        if entry is None:
            entry = self._calls[key] = {"id": call["id"], "function": {"name": fn.get("name") or "", "arguments": ""}}
            out.append(ToolCallStart(id=entry["id"], name=entry["function"]["name"]))
        entry.update({k: v for k, v in call.items() if k not in _KNOWN_CALL_KEYS and v is not None})
        if fn.get("arguments"):
            entry["function"]["arguments"] += fn["arguments"]
            out.append(ToolCallDelta(id=entry["id"], partial_json=fn["arguments"]))
        return out

    def finish(self) -> list[StreamEvent]:
        raw = {
            "model": self._model,
            "choices": [
                {
                    "message": {
                        "content": self._text,
                        "reasoning": self._reasoning,
                        "tool_calls": list(self._calls.values()),
                    },
                    "finish_reason": self._finish,
                }
            ],
            "usage": self._usage,
        }
        response = from_response(self._provider, raw)
        return [*(ToolCallEnd(call=c) for c in response.message.tool_calls), StreamDone(response=response)]


class OpenAICompatAdapter:
    def __init__(self, provider: str, base_url: str, api_key: str | None) -> None:
        self.provider = provider
        # Ollama 不驗金鑰，但 SDK 要求非空字串
        self._client = openai.AsyncOpenAI(base_url=base_url, api_key=api_key or "unused")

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
            response = await self._client.chat.completions.create(
                model=model, max_tokens=max_tokens, **to_request(self.provider, system, messages, tools, effort)
            )
        except openai.APIStatusError as exc:
            raise ProviderError(self.provider, str(exc.message), status=exc.status_code) from exc
        except openai.APIConnectionError as exc:
            raise ProviderError(self.provider, f"連線失敗：{exc}") from exc
        return from_response(self.provider, response.model_dump(mode="json", exclude_none=True))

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
        accumulator = StreamAccumulator(self.provider)
        try:
            chunks = await self._client.chat.completions.create(
                model=model,
                max_tokens=max_tokens,
                stream=True,
                stream_options={"include_usage": True},  # 不加的話 OpenAI／Ollama 串流不回用量
                **to_request(self.provider, system, messages, tools, effort),
            )
            async for chunk in chunks:
                for out in accumulator.feed(chunk.model_dump(mode="json", exclude_none=True)):
                    yield out
        except openai.APIStatusError as exc:
            raise ProviderError(self.provider, str(exc.message), status=exc.status_code) from exc
        except openai.APIConnectionError as exc:
            raise ProviderError(self.provider, f"連線失敗：{exc}") from exc
        except openai.APIError as exc:  # 串流途中的錯誤
            raise ProviderError(self.provider, f"串流中斷：{exc}") from exc
        for out in accumulator.finish():
            yield out


GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"
