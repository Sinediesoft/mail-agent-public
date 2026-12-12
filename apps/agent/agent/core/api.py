"""前端用的 `/api`（P4-1，決策 #45、#46）。

只聽 127.0.0.1，瀏覽器經 Next.js 同源轉送；不做登入，所以要擋兩種從瀏覽器打進來的攻擊：
- 其他網站在你的瀏覽器裡偷打本機 API：有 Origin 就必須是本機。
- DNS rebinding（惡意網域解析到 127.0.0.1）：Host／X-Forwarded-Host 必須是本機名稱。
不是瀏覽器的本機程式（curl、測試）不帶 Origin，照樣可以呼叫。
"""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from typing import Any
from urllib.parse import urlsplit

from fastapi import APIRouter, Body, FastAPI, Header, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.middleware.base import BaseHTTPMiddleware

from agent.core.approvals import ApprovalStore
from agent.core.approvals import Conflict as ApprovalConflict
from agent.core.approvals import NotFound as ApprovalNotFound
from agent.core.approvals import view as approval_view
from agent.core.chat import BadRequest, Busy, ChatService, NotFound
from agent.core.episodes import EpisodeAdmin
from agent.core.gate import InvalidArguments
from agent.core.memory import Conflict, MemoryStore, Proposal, parse_proposal
from agent.core.memory import NotFound as MemoryNotFound
from agent.core.settings import Budget, SettingsError, SettingsService

LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

MenuLoader = Callable[[], Awaitable[dict[str, Any]]]


def is_local_request(headers: Any) -> str | None:
    """回傳擋下的原因；None＝放行。"""
    allowed = LOCAL_HOSTS | frozenset(
        host.strip().lower() for host in os.environ.get("AGENT_API_ALLOWED_HOSTS", "").split(",") if host.strip())
    for name in ("host", "x-forwarded-host"):
        value = headers.get(name)
        if value and (urlsplit(f"//{value}").hostname or "").lower() not in allowed:
            return f"{name} 不是本機：{value}"
    origin = headers.get("origin")
    if origin is not None:
        parts = urlsplit(origin)
        if parts.scheme not in ("http", "https") or (parts.hostname or "").lower() not in allowed:
            return f"origin 不是本機：{origin}"
    return None


class LocalOnly(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        if request.url.path.startswith("/api/"):
            reason = is_local_request(request.headers)
            if reason:
                return JSONResponse({"error": "forbidden", "detail": reason}, status_code=403)
        return await call_next(request)


class NewConversation(BaseModel):
    mode: str | None = None
    model: str | None = None


class ConversationPatch(BaseModel):
    title: str | None = None
    mode: str | None = None
    model: str | None = None
    clear_model: bool = False


class NewMessage(BaseModel):
    text: str = Field(max_length=20_000)


class ModeBody(BaseModel):
    candidates: list[list[str]] = Field(max_length=20)
    effort: str | None = None
    fallback: str | None = None


def _error(exc: Exception) -> JSONResponse:
    status = {NotFound: 404, Busy: 409, BadRequest: 400, SettingsError: 400}[type(exc)]
    return JSONResponse({"error": str(exc) or type(exc).__name__}, status_code=status)


def sse(event_type: str, data: dict[str, Any], seq: int | None = None) -> str:
    head = f"id: {seq}\n" if seq is not None else ""
    return f"{head}event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_router(chat: ChatService, menu: MenuLoader) -> APIRouter:
    r = APIRouter(prefix="/api")

    @r.get("/models")
    async def models() -> dict[str, Any]:
        return await menu()

    @r.get("/conversations")
    async def conversations() -> dict[str, Any]:
        return {"conversations": await chat.list()}

    @r.post("/conversations", status_code=201)
    async def create(body: NewConversation):
        try:
            return await chat.create(body.mode, body.model)
        except BadRequest as exc:
            return _error(exc)

    @r.get("/conversations/{cid}")
    async def get(cid: str):
        try:
            return await chat.get(cid)
        except NotFound as exc:
            return _error(exc)

    @r.get("/conversations/{cid}/context")
    async def context(cid: str):
        try:
            return await chat.context(cid)
        except NotFound as exc:
            return _error(exc)

    @r.patch("/conversations/{cid}")
    async def patch(cid: str, body: ConversationPatch):
        try:
            return await chat.update(cid, title=body.title, mode=body.mode, model=body.model,
                                     clear_model=body.clear_model)
        except (NotFound, BadRequest) as exc:
            return _error(exc)

    @r.delete("/conversations/{cid}", status_code=204)
    async def remove(cid: str):
        try:
            await chat.delete(cid)
        except (NotFound, Busy) as exc:
            return _error(exc)
        return None

    @r.post("/conversations/{cid}/messages", status_code=202)
    async def send(cid: str, body: NewMessage):
        try:
            return await chat.send(cid, body.text)
        except (NotFound, Busy, BadRequest) as exc:
            return _error(exc)

    @r.post("/runs/{run_id}/stop")
    async def stop(run_id: str):
        return {"stopped": chat.stop(run_id)}

    @r.get("/runs/{run_id}/events")
    async def events(run_id: str, after: int = 0, last_event_id: str | None = Header(default=None)):
        """SSE：從 after（或瀏覽器自動帶的 Last-Event-ID）之後重播，再接上即時事件。執行已不在記憶體就 404，前端改讀資料庫。"""
        if last_event_id and last_event_id.isdigit():
            after = max(after, int(last_event_id))
        if chat.hub.get(run_id) is None:
            return JSONResponse({"error": "這次執行已經不在記憶體裡"}, status_code=404)

        async def body() -> AsyncIterator[str]:
            yield ": connected\n\n"  # 先送出標頭，前端馬上知道連上了
            async for item in chat.events(run_id, after):
                yield ": ping\n\n" if item is None else sse(item.type, item.data, item.seq)
            yield sse("end", {})

        return StreamingResponse(body(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"})

    return r


def create_settings_router(settings: SettingsService) -> APIRouter:
    """設定頁（P4-4）。金鑰只能看末 4 碼與狀態，沒有寫入金鑰的端點（決策 #48）。"""
    r = APIRouter(prefix="/api")

    @r.get("/settings")
    async def overview() -> dict[str, Any]:
        return await settings.overview()

    @r.post("/settings/providers/refresh")
    async def refresh_providers() -> dict[str, Any]:
        await settings.reload_providers()
        return {"providers": await settings.providers()}

    @r.put("/settings/modes/{mode_id}")
    async def save_mode(mode_id: str, body: ModeBody):
        try:
            await settings.save_mode(mode_id, body.candidates, body.effort, body.fallback)
        except SettingsError as exc:
            return _error(exc)
        return await settings.overview()

    @r.delete("/settings/modes/{mode_id}")
    async def reset_mode(mode_id: str):
        try:
            await settings.reset_mode(mode_id)
        except SettingsError as exc:
            return _error(exc)
        return await settings.overview()

    @r.put("/settings/budget")
    async def save_budget(body: Budget) -> dict[str, Any]:
        await settings.store.save_budget(body)
        return await settings.overview()

    @r.get("/usage")
    async def usage(days: int = Query(30, ge=1, le=90)) -> dict[str, Any]:
        return await settings.store.usage(days)

    return r


RuleParser = Callable[[Mapping[str, Any]], Proposal]


def create_memory_router(memory: MemoryStore, rules: RuleParser | None = None) -> APIRouter:
    """記憶與分類規則（P6-2、P6-6）：列表、確認／拒絕／撤銷、編輯存新版本、不要再提、刪除。
    分類規則的格式屬於郵件模組，由 rules 解析。"""
    r = APIRouter(prefix="/api")
    actions = {"confirm": memory.confirm, "reject": memory.reject, "undo": memory.undo,
               "mute": memory.mute, "unmute": memory.unmute}
    parsers: dict[str, RuleParser] = {"semantic": parse_proposal, **({"procedural": rules} if rules else {})}

    async def run(call: Awaitable[Any]) -> Any:
        try:
            return await call
        except MemoryNotFound as exc:
            return JSONResponse({"error": str(exc)}, status_code=404)
        except Conflict as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)
        except InvalidArguments as exc:
            return JSONResponse({"error": str(exc)}, status_code=422)

    @r.get("/memories")
    async def items() -> dict[str, Any]:
        return {"items": await memory.list()}

    @r.get("/memories/current")
    async def current(ids: str = Query(..., pattern=r"^\d+(,\d+){0,49}$")) -> dict[str, Any]:
        return {"items": await memory.current([int(x) for x in ids.split(",")])}

    @r.post("/memories/{memory_id}/{action}", status_code=204)
    async def act(memory_id: int, action: str):
        if action not in actions:
            return JSONResponse({"error": f"沒有 {action} 這個動作"}, status_code=404)
        return await run(actions[action](memory_id))

    @r.put("/memories/{memory_id}")
    async def edit(memory_id: int, body: dict[str, Any] = Body(...)):
        parse = parsers.get(body.get("layer"))
        if parse is None:
            return JSONResponse({"error": "layer 要是 semantic 或 procedural"}, status_code=422)

        async def go() -> dict[str, int]:
            return {"id": await memory.edit(memory_id, parse({**body, "replaces": None}))}

        return await run(go())

    @r.delete("/memories/{memory_id}", status_code=204)
    async def delete(memory_id: int):
        return await run(memory.delete(memory_id))

    return r


def create_episode_router(episodes: EpisodeAdmin) -> APIRouter:
    """情節（P6-6，#102）：列表、不要再提／恢復、刪除；摘要不能改。"""
    r = APIRouter(prefix="/api")

    @r.get("/episodes")
    async def items() -> dict[str, Any]:
        return {"items": await episodes.list()}

    @r.post("/episodes/{episode_id}/{action}", status_code=204)
    async def act(episode_id: int, action: str):
        if action not in ("mute", "unmute"):
            return JSONResponse({"error": f"沒有 {action} 這個動作"}, status_code=404)
        if not await episodes.set_muted(episode_id, action == "mute"):
            return JSONResponse({"error": f"找不到情節 #{episode_id}"}, status_code=404)
        return None

    @r.delete("/episodes/{episode_id}", status_code=204)
    async def delete(episode_id: int):
        if not await episodes.delete(episode_id):
            return JSONResponse({"error": f"找不到情節 #{episode_id}"}, status_code=404)
        return None

    return r


def create_approval_router(store: ApprovalStore) -> APIRouter:
    """送審（P7-1）：列表與網頁上的核准、拒絕、重試。核准就立即寄出（P7-2，#124），回傳寄完後的狀態。"""
    r = APIRouter(prefix="/api")

    @r.get("/approvals")
    async def items(status: str | None = None, conversation_id: str | None = None) -> dict[str, Any]:
        return {"items": await store.list(status=status, conversation_id=conversation_id)}

    @r.post("/approvals/{approval_id}/{action}")
    async def act(approval_id: int, action: str):
        actions = {"approve": lambda: store.approve(approval_id, via="web"),
                   "reject": lambda: store.decide(approval_id, "reject", actor="user", via="web"),
                   "retry": lambda: store.retry(approval_id)}
        if action not in actions:
            return JSONResponse({"error": f"沒有 {action} 這個動作"}, status_code=404)
        try:
            a = await actions[action]()
        except ApprovalNotFound:
            return JSONResponse({"error": f"找不到送審 #{approval_id}"}, status_code=404)
        except ApprovalConflict as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)
        return approval_view(a)

    return r


def mount(app: FastAPI, chat: ChatService, menu: MenuLoader, settings: SettingsService | None = None,
          memory: MemoryStore | None = None, rules: RuleParser | None = None,
          episodes: EpisodeAdmin | None = None, approvals: ApprovalStore | None = None) -> None:
    app.add_middleware(LocalOnly)
    app.include_router(create_router(chat, menu))
    if settings is not None:
        app.include_router(create_settings_router(settings))
    if memory is not None:
        app.include_router(create_memory_router(memory, rules))
    if episodes is not None:
        app.include_router(create_episode_router(episodes))
    if approvals is not None:
        app.include_router(create_approval_router(approvals))
