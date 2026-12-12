"""Hermes 的 /v1/chat/completions → 內部串流事件。

Hermes 自己經 MCP 跑完整個工具回合，所以一次 stream 就是一整次執行；工具呼叫不在這個串流裡
（hermes.tool.progress 只有名稱，完整的參數與結果由 MCP 伺服器那端提供，見 agent.core.hermes）。
不帶 X-Hermes-Session-Id：歷史一律由我們送，專案資料庫是唯一來源。
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx2

from agent.providers.base import ProviderError
from agent.providers.messages import (
    Effort,
    Message,
    ModelResponse,
    StopReason,
    StreamDone,
    StreamEvent,
    TextBlock,
    TextDelta,
    ToolSpec,
    Usage,
)

PROVIDER = "hermes"
_STOP: dict[str, StopReason] = {"stop": "end_turn", "length": "max_tokens"}
_HTTP_ERRORS = {401: "API 金鑰不符", 429: "還在處理上一次執行，請稍後再試"}


class HermesAdapter:
    provider = PROVIDER

    def __init__(self, base_url: str, key: str, transport: httpx2.AsyncBaseTransport | None = None) -> None:
        self._client_args: dict[str, Any] = {
            "base_url": base_url, "headers": {"Authorization": f"Bearer {key}"}, "trust_env": False,
            "timeout": httpx2.Timeout(10, read=180), "transport": transport}

    async def stream(
        self, *, model: str, system: str, messages: list[Message], tools: list[ToolSpec] | None = None,
        max_tokens: int = 1024, effort: Effort | None = None,
    ) -> AsyncIterator[StreamEvent]:
        body = {"model": "hermes-agent", "stream": True, "messages": [
            {"role": "system", "content": system}, *({"role": m.role, "content": m.text} for m in messages)]}
        text, finish, usage = "", None, Usage()
        try:
            async with (httpx2.AsyncClient(**self._client_args) as client,
                        client.stream("POST", "/v1/chat/completions", json=body) as response):
                if response.status_code != 200:
                    raise ProviderError(PROVIDER, _HTTP_ERRORS.get(response.status_code, f"HTTP {response.status_code}"),
                                        status=response.status_code)
                async for chunk in _chunks(response.aiter_lines()):
                    if raw := chunk.get("usage"):
                        usage = _usage(raw)
                    for choice in chunk.get("choices", []):
                        if delta := choice.get("delta", {}).get("content"):
                            text += delta
                            yield TextDelta(text=delta)
                        if finish := choice.get("finish_reason") or finish:
                            if finish not in _STOP:
                                raise ProviderError(PROVIDER, (chunk.get("error") or {}).get("message") or "沒有完成這次回覆")
        except httpx2.HTTPError as exc:
            raise ProviderError(PROVIDER, f"連線失敗（{type(exc).__name__}）") from exc
        if finish is None:
            raise ProviderError(PROVIDER, "回覆傳到一半中斷")
        yield StreamDone(response=ModelResponse(
            provider=PROVIDER, model=model, stop_reason=_STOP[finish], raw_stop_reason=finish, usage=usage,
            message=Message(role="assistant", content=[TextBlock(text=text)] if text else [])))


async def _chunks(lines: AsyncIterator[str]) -> AsyncIterator[dict[str, Any]]:
    """只取標準的 data 事件；有名稱的事件（hermes.tool.progress、hermes.status）略過。"""
    event = ""
    async for line in lines:
        if not line:
            event = ""
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:") and not event:
            data = line[5:].strip()
            if data == "[DONE]":
                return
            yield json.loads(data)


def _usage(raw: dict[str, Any]) -> Usage:
    cached = (raw.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    return Usage(input_tokens=(raw.get("prompt_tokens") or 0) - cached, cache_read_tokens=cached,
                 output_tokens=raw.get("completion_tokens") or 0)
