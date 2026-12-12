"""執行中心（決策 #46）：執行在背景跑，跟瀏覽器連線脫鉤。

每次執行的事件依序編號暫存在記憶體；訂閱者（SSE）從任意編號開始重播，再接上即時事件。
執行結束後事件再留 KEEP_SECONDS 秒，讓剛好重新整理的頁面還接得上；之後以資料庫為準。
服務重啟時暫存會消失，還在跑的執行由呼叫端在資料庫標成中斷。
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger("agent.runs")

KEEP_SECONDS = 600
HEARTBEAT_SECONDS = 15


@dataclass(frozen=True)
class RunEvent:
    seq: int  # 從 1 開始
    type: str
    data: dict[str, Any]


@dataclass
class RunHandle:
    """交給執行本體的把手：送事件、看是不是被要求停止。"""

    id: str
    conversation_id: str
    events: list[RunEvent] = field(default_factory=list)
    done: bool = False
    stopping: bool = False
    _wake: asyncio.Event = field(default_factory=asyncio.Event)
    _task: asyncio.Task[None] | None = None

    def emit(self, type: str, data: dict[str, Any]) -> None:
        self.events.append(RunEvent(len(self.events) + 1, type, data))
        self._notify()

    def _notify(self) -> None:
        wake, self._wake = self._wake, asyncio.Event()
        wake.set()


Body = Callable[[RunHandle], Awaitable[None]]


class RunHub:
    def __init__(self, keep_seconds: float = KEEP_SECONDS) -> None:
        self._runs: dict[str, RunHandle] = {}
        self._keep = keep_seconds

    def start(self, run_id: str, conversation_id: str, body: Body) -> RunHandle:
        handle = RunHandle(run_id, conversation_id)
        self._runs[run_id] = handle

        async def go() -> None:
            try:
                await body(handle)
            except BaseException:  # 本體自己負責收尾；漏網的只記錄，不讓 task 例外沒人接
                log.exception("執行 %s 沒有正常收尾", run_id)
            finally:
                handle.done = True
                handle._notify()
                asyncio.get_running_loop().call_later(self._keep, self._runs.pop, run_id, None)

        handle._task = asyncio.create_task(go(), name=f"run {run_id}")
        return handle

    def get(self, run_id: str) -> RunHandle | None:
        return self._runs.get(run_id)

    def active(self, conversation_id: str) -> RunHandle | None:
        return next((h for h in self._runs.values() if h.conversation_id == conversation_id and not h.done), None)

    def stop(self, run_id: str) -> bool:
        handle = self._runs.get(run_id)
        if handle is None or handle.done or handle._task is None:
            return False
        handle.stopping = True
        handle._task.cancel()
        return True

    async def subscribe(
        self, run_id: str, after: int = 0, *, heartbeat: float = HEARTBEAT_SECONDS
    ) -> AsyncIterator[RunEvent | None]:
        """依序吐出編號大於 after 的事件，執行結束且吐完就停；None＝心跳（太久沒事件時）。"""
        handle = self._runs.get(run_id)
        if handle is None:
            raise KeyError(run_id)
        sent = after
        while True:
            wake = handle._wake
            while sent < len(handle.events):
                yield handle.events[sent]
                sent += 1
            if handle.done:
                return
            try:
                await asyncio.wait_for(wake.wait(), heartbeat)
            except TimeoutError:
                yield None

    async def shutdown(self) -> None:
        tasks = [h._task for h in self._runs.values() if h._task and not h.done]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
