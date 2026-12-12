"""Adapter 的共同介面。"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol

from agent.providers.messages import (
    Effort,
    Message,
    ModelResponse,
    StreamEvent,
    ToolSpec,
)


class ProviderError(RuntimeError):
    """呼叫供應商失敗（金鑰無效、額度用盡、請求格式錯誤…），附上供應商名稱與原始訊息。"""

    def __init__(self, provider: str, message: str, *, status: int | None = None) -> None:
        super().__init__(f"{provider}: {message}")
        self.provider = provider
        self.status = status


class Adapter(Protocol):
    provider: str  # 供應商名稱，對應 ProviderData.provider

    async def complete(
        self,
        *,
        model: str,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        max_tokens: int = 1024,
        effort: Effort | None = None,
    ) -> ModelResponse: ...

    def stream(
        self,
        *,
        model: str,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        max_tokens: int = 1024,
        effort: Effort | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """依序產生增量事件，最後一個一定是 StreamDone（決策 #18）。"""
        ...
