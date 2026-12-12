"""Hermes 對話引擎：把 Hermes 的文字串流和它經 MCP 打回來的工具呼叫，合成跟 run_agent 一樣的事件。

Hermes 的 MCP 呼叫不會說自己屬於哪次執行，所以同一時間只准一次：工具呼叫一律記在當下那次執行上，
沒有執行在跑時不讀任何信。背景分類（#132）也占同一個位置，但不能用工具；對話要用時，分類讓給對話。
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Protocol
from uuid import uuid4

from agent.core.loop import Appended, LoopEvent, RunDone, StepStart, ToolDone
from agent.providers.base import Adapter, ProviderError
from agent.providers.hermes_adapter import PROVIDER
from agent.providers.messages import (
    Message,
    ModelResponse,
    StreamDone,
    TextBlock,
    TextDelta,
    ToolCallBlock,
    ToolCallEnd,
    ToolResultBlock,
)
from agent.providers.usage import Purpose, UsageMeter

log = logging.getLogger("agent.hermes")

MODEL = "gpt-6-sol"  # 只用來顯示與記用量；實際模型由 infra/vps/hermes-codex-config.yaml 決定
SELECTION = f"{PROVIDER}/{MODEL}"
MENU_ITEM = {"provider": PROVIDER, "model_id": MODEL, "label": "GPT-6 Sol（Hermes）", "selectable": True,
             "note": "只讀 範例求職平台 的信"}
NO_RUN = "目前沒有進行中的對話，不能查信。"
NO_TOOLS = "背景工作不能查信，只根據已給的內容回答。"
TOOL_FAILED = "工具沒有完成，請稍後再試。"
SENSITIVE = "這項工作含敏感內容，已暫停。可在 Gmail 手動處理。"

ReadTool = Callable[[ToolCallBlock, str], Awaitable[ToolResultBlock]]  # (呼叫, run_id) → 結果


def text_turns(messages: Iterable[Message]) -> list[Message]:
    """Hermes 只收文字：拿掉工具呼叫與結果，同一輪被工具切開的回覆併成一則。"""
    out: list[Message] = []
    for m in messages:
        text = m.text.strip()
        if not text:
            continue
        if out and out[-1].role == m.role == "assistant":
            text = f"{out.pop().text}\n\n{text}"
        out.append(Message(role=m.role, content=[TextBlock(text=text)]))
    return out


@dataclass
class _Run:
    id: str
    background: bool = False  # 背景分類：不能用工具，對話來了要等它做完
    queue: asyncio.Queue[Any] = field(default_factory=asyncio.Queue)
    tools: asyncio.Lock = field(default_factory=asyncio.Lock)  # 一次一個工具，卡片與結果才會成對


class Completer(Protocol):
    """`HermesEngine.complete`：背景分類（#132）與情節摘要（#136）用。"""

    async def complete(self, meter: UsageMeter, *, purpose: Purpose, system: str, prompt: str) -> ModelResponse: ...


class HermesEngine:
    def __init__(self, adapter: Adapter, *, system: str, read: ReadTool, sensitive: Callable[[str], str | None],
                 reply_sensitive: Callable[[str], str | None] | None = None) -> None:
        """reply_sensitive 檢查 Hermes 自己之前的回覆：內容來自已篩過的 範例求職平台 信，可以比使用者的話寬（#140）。"""
        self._adapter, self._system, self._read, self._sensitive = adapter, system, read, sensitive
        self._reply_sensitive = reply_sensitive or sensitive
        self._active: _Run | None = None
        self._free = asyncio.Event()  # 位置空著時 set
        self._free.set()
        self._chats_waiting = 0

    async def acquire(self, run_id: str) -> bool:
        """對話占住唯一的執行位置；別的對話在跑就回 False。背景分類在跑時等它做完（一封幾秒）。
        events 結束時放開，沒跑到 events 的要自己 release。"""
        self._chats_waiting += 1
        try:
            while self._active is not None and self._active.background:
                await self._free.wait()
        finally:
            self._chats_waiting -= 1
        if self._active is not None:
            return False
        self._take(_Run(run_id))
        return True

    def release(self) -> None:
        self._active = None
        self._free.set()

    def _take(self, run: _Run) -> None:
        self._active = run
        self._free.clear()

    async def complete(self, meter: UsageMeter, *, purpose: Purpose, system: str, prompt: str) -> ModelResponse:
        """背景工作跑一次不能用工具的執行，回完整回覆。等位置空出來；有對話在等就讓它先。"""
        while self._active is not None or self._chats_waiting:
            await (self._free.wait() if self._active is not None else asyncio.sleep(0.05))
        self._take(_Run(uuid4().hex, background=True))
        try:
            async for event in meter.stream(self._adapter, purpose=purpose, model=MODEL, system=system,
                                            messages=[Message.user(prompt)]):
                if isinstance(event, StreamDone):
                    return event.response
            raise ProviderError(PROVIDER, "沒有收到完整回覆")
        finally:
            self.release()

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        """MCP 伺服器收到 Hermes 的工具呼叫。"""
        run = self._active
        if run is None:
            return NO_RUN
        if run.background:
            return NO_TOOLS
        async with run.tools:
            if run is not self._active:  # 排隊等前一個工具時，執行已經結束
                return NO_RUN
            call = ToolCallBlock(id=uuid4().hex, name=name, arguments=arguments)
            result = ToolResultBlock(call_id=call.id, content=[TextBlock(text=TOOL_FAILED)], is_error=True)
            run.queue.put_nowait(ToolCallEnd(call=call))
            try:
                result = await self._read(call, run.id)
            except Exception:
                log.exception("Hermes 工具 %s 失敗", name)
            finally:  # Hermes 逾時取消這個請求時，卡片也要有結果
                run.queue.put_nowait(ToolDone(call, result))
            if run is not self._active:  # 讀信途中按了停止
                return NO_RUN
            return "".join(b.text for b in result.content if isinstance(b, TextBlock))

    @asynccontextmanager
    async def events(self, meter: UsageMeter, messages: list[Message], *,
                     note: str = "") -> AsyncIterator[AsyncIterator[LoopEvent]]:
        """跑一次執行（要先 acquire）。"""
        run = self._active
        assert run is not None
        try:
            async with aclosing(self._events(run, meter, messages, self._system + note)) as events:
                yield events
        finally:
            self.release()

    async def _events(self, run: _Run, meter: UsageMeter, messages: list[Message],
                      system: str) -> AsyncIterator[LoopEvent]:
        step = 0

        def finish(stop, error: str | None = None) -> RunDone:
            return RunDone(run_id=run.id, stop=stop, steps=step, cost_usd=Decimal(0), messages=messages, error=error)

        said = "\n".join([system, *(m.text for m in messages if m.role == "user")])
        replied = "\n".join(m.text for m in messages if m.role == "assistant")
        if self._sensitive(said) or self._reply_sensitive(replied):
            yield finish("sensitive", SENSITIVE)
            return

        async def pump() -> None:
            try:
                async for event in meter.stream(self._adapter, purpose="chat", model=MODEL, system=system,
                                                messages=messages):
                    run.queue.put_nowait(event)
            except Exception as exc:  # noqa: BLE001 — 交給下面的迴圈處理
                run.queue.put_nowait(exc)

        step, text = 1, ""  # text：還沒存進對話的回覆
        yield StepStart(step)
        task = asyncio.create_task(pump())
        try:
            while True:
                event = await run.queue.get()
                match event:
                    case TextDelta():
                        text += event.text
                        yield event
                    case ToolCallEnd(call=call):
                        yield event
                        said, text = text, ""
                        yield Appended(Message(role="assistant", content=[*_text(said), call]))
                    case ToolDone(result=result):
                        yield event
                        yield Appended(Message(role="user", content=[result]))
                        step += 1
                        yield StepStart(step)
                    case StreamDone(response=response):
                        yield event
                        if said := _text(text):
                            yield Appended(Message(role="assistant", content=said))
                        yield finish("max_tokens" if response.stop_reason == "max_tokens" else "done")
                        return
                    case ProviderError():
                        if said := _text(text):
                            yield Appended(Message(role="assistant", content=said))
                        yield finish("error", str(event))
                        return
                    case _:
                        raise event
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


def _text(text: str) -> list[TextBlock]:
    return [TextBlock(text=text)] if text.strip() else []
