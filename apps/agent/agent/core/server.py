"""常駐服務的內部入口（決策 #29）：`POST /internal/events/{來源}`、`POST /internal/jobs/{名稱}`。

只聽 127.0.0.1，呼叫端是 n8n；每個請求都要通過 HMAC 簽章（agent.core.signing）。
核心不認識任何模組：處理函式由模組登記進 `Routes`。驗證通過就回 202，
處理放到背景執行，n8n 不必等判讀跑完。
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Literal

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from agent.core.signing import SIGNATURE_HEADER, TIMESTAMP_HEADER, check

log = logging.getLogger("agent.server")

Handler = Callable[[Mapping[str, Any]], Awaitable[None]]


@dataclass
class Routes:
    events: dict[str, Handler] = field(default_factory=dict)
    jobs: dict[str, Handler] = field(default_factory=dict)


class Background:
    """背景處理：保留 task 參照（避免被回收），例外寫進紀錄。"""

    def __init__(self) -> None:
        self._tasks: set[asyncio.Task[None]] = set()

    def start(self, label: str, coro: Awaitable[None]) -> None:
        async def run() -> None:
            started = time.monotonic()
            try:
                await coro
            except Exception:
                log.exception("%s 失敗", label)
            else:
                log.info("%s 完成（%.1f 秒）", label, time.monotonic() - started)

        task = asyncio.create_task(run(), name=label)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def drain(self) -> None:
        while self._tasks:
            await asyncio.gather(*list(self._tasks))


Hook = Callable[[], Awaitable[None]]


def create_app(routes: Routes, secret: bytes, *, clock: Callable[[], float] = time.time,
               startup: Sequence[Hook] = (), shutdown: Sequence[Hook] = ()) -> FastAPI:
    background = Background()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        for hook in startup:
            await hook()
        yield
        for hook in shutdown:
            await hook()
        await background.drain()

    app = FastAPI(title="mail-agent", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.background = background

    @app.get("/healthz")
    async def healthz() -> dict[str, bool]:
        return {"ok": True}

    @app.post("/internal/{kind}/{name}", status_code=202)
    async def internal(kind: Literal["events", "jobs"], name: str, request: Request) -> JSONResponse:
        body = await request.body()
        reason = check(secret, request.headers.get(TIMESTAMP_HEADER), request.headers.get(SIGNATURE_HEADER),
                       body, clock())
        if reason:
            log.warning("拒絕 /internal/%s/%s：%s", kind, name, reason)
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        handler = (routes.events if kind == "events" else routes.jobs).get(name)
        if handler is None:
            return JSONResponse({"error": f"沒有登記 {kind}/{name}"}, status_code=404)
        try:
            payload = json.loads(body) if body.strip() else {}
        except ValueError:
            payload = None
        if not isinstance(payload, dict):
            return JSONResponse({"error": "body 必須是 JSON 物件"}, status_code=400)
        background.start(f"{kind}/{name}", handler(payload))
        return JSONResponse({"accepted": True}, status_code=202)

    return app
