"""常駐服務入口：把各模組登記到核心的內部入口（決策 #29）。

啟動：./infra/start-agent.sh（uvicorn，只聽 127.0.0.1:8100）
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from datetime import UTC, datetime
from functools import partial
from typing import Any

from fastapi import APIRouter, FastAPI
from fastapi.responses import JSONResponse
from sqlalchemy import func, select, update

from contextlib import asynccontextmanager

from agent.core.api import mount
from agent.core.approvals import ApprovalStore
from agent.core.audit import db_recorder
from agent.core.chat import ChatDeps, ChatExtension, ChatService, models_payload
from agent.core.embed import Embedder
from agent.core.episodes import (
    EPISODE_RULES,
    EPISODE_SPECS,
    EpisodeAdmin,
    EpisodeReader,
    EpisodeSearch,
    EpisodeWriter,
)
from agent.core import hermes
from agent.core.line import LineChat
from agent.core.memory import MEMORY_SEARCH_RULES, MEMORY_SEARCH_SPECS, MemoryReader, MemorySearch, MemoryStore
from agent.core.settings import SettingsService, SettingsStore
from agent.core.secrets import require_secret
from agent.core.gate import Gate
from agent.core.server import Routes, create_app
from agent.db.engine import make_engine, make_sessionmaker
from agent.db.tables import EmailRecord
from agent.mcp.endpoints import ACTION_TOOLS, MAIL_TOOLS, McpToolError, call_text, caller_for, list_specs
from agent.mcp import hermes_tools, notify_tools
from agent.modules.mail import approval, hermes_mail, hermes_probe
from agent.modules.mail.classify import HermesClassifier, LlmClassifier
from agent.modules.mail.formatting import senders
from agent.modules.mail.procedural import Procedures, parse_rule
from agent.modules.mail.prompts import CHAT_SYSTEM, HERMES_SYSTEM, with_now
from agent.modules.mail.sensitive import sensitive_text_reason
from agent.modules.mail.sync import DbCursorStore, LabelAdds, MailSync, mcp_listers, n8n_json
from agent.modules.mail.tools import CHAT_TOOLS, RULES
from agent.modules.mail.triage import GateTools, Triage
from agent.providers.hermes_adapter import HermesAdapter
from agent.providers.registry import build_menu, load_registry, refresh
from agent.providers.keys import provider_keys
from agent.providers.routing import ModelKey, available_models, build_adapters
from agent.providers.usage import UsageMeter

log = logging.getLogger("agent")


async def call_mail_tool(name: str, arguments: dict[str, Any]) -> str:
    # 在 client 裡丟出的例外會被 MCP SDK 的 TaskGroup 包成 ExceptionGroup，先接住、離開後再丟
    async with MAIL_TOOLS.client() as client:
        try:
            return await call_text(client, name, arguments)
        except McpToolError as exc:
            error = exc
    raise error


async def call_action_tool(name: str, arguments: dict[str, Any]) -> str:
    """action-tools（#125）：只有核准執行器與通知用；模型的工具清單不含這裡的工具。"""
    async with ACTION_TOOLS.client() as client:
        try:
            return await call_text(client, name, arguments)
        except McpToolError as exc:
            error = exc
    raise error


def build() -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s：%(message)s")
    sessionmaker = make_sessionmaker(make_engine())

    async def menu():
        async with sessionmaker() as session:
            return build_menu(*await load_registry(session))

    async def available() -> set[ModelKey]:
        return available_models(await menu())

    adapters = build_adapters()
    meter = UsageMeter(sessionmaker)
    store = SettingsStore(sessionmaker)
    approvals = ApprovalStore(sessionmaker, execute=approval.GmailSender(call_mail_tool, call_action_tool))

    engine, hermes_server = None, None
    if hermes_url := os.environ.get("AGENT_HERMES_URL"):
        engine = hermes.HermesEngine(HermesAdapter(hermes_url, require_secret("HERMES_API_KEY")), system=HERMES_SYSTEM,
                                     read=hermes_mail.read_tool(call_mail_tool, db_recorder(sessionmaker),
                                                                hermes_mail.sender(approvals, sessionmaker, call_mail_tool)),
                                     sensitive=sensitive_text_reason,
                                     reply_sensitive=partial(sensitive_text_reason, senders=False))
        host, port = os.environ.get("AGENT_HERMES_MCP_HOST", "127.0.0.1"), 8200
        hermes_server = hermes_tools.ToolServer(hermes_tools.build(engine.call_tool, host, port), host, port)
    # 有 Hermes 就分類也走 Hermes（#132），跟網頁／LINE 對話共用一個執行位置
    classifier = (HermesClassifier(engine, meter) if engine is not None
                  else LlmClassifier(meter, adapters, available, modes=store.modes))
    embedder = Embedder()  # 長期記憶（P6），嵌入走本機 Ollama
    procedures = Procedures(sessionmaker, embedder)  # 程序記憶（P6-4）

    async def reload_providers():
        """重讀 secrets.env 的金鑰、換掉 Adapter、重新偵測（決策 #48）。同一個 dict 原地更新，各處拿到的都是新的。"""
        keys = provider_keys()
        fresh = build_adapters(keys)
        adapters.clear()
        adapters.update(fresh)
        checks = await refresh(sessionmaker, datetime.now(UTC), keys)
        log.info("模型登錄表：%s", "、".join(f"{c.provider} {c.status}" for c in checks))
        return checks

    async def triage(ids: list[str]) -> None:
        # 一批信共用一個 MCP 連線；讀信、貼標籤都經權限閘（用途 triage）
        async with MAIL_TOOLS.client() as client:
            tools = GateTools(Gate(RULES, await list_specs(client), record=db_recorder(sessionmaker)),
                              caller_for(client))
            budget = await store.budget()
            await Triage(sessionmaker, classifier, tools.read, tools.label,
                         daily_budget=budget.triage_daily_usd, procedures=procedures,
                         pause_sensitive=os.environ.get("AGENT_SENSITIVE_POLICY") == "pause").process(ids)

    async def label_changes(adds: LabelAdds) -> None:
        # 使用者在 Gmail 手動改 AI/ 分類標籤（#89）：標籤 ID 換成名稱，和現行分類不同就記成修正
        async with MAIL_TOOLS.client() as client:
            call = caller_for(client)
            names = {label["id"]: label["name"] for label in n8n_json(await call("list_labels", {})).get("labels", [])}
            tools = GateTools(Gate(RULES, await list_specs(client), record=db_recorder(sessionmaker)), call)
            await procedures.gmail_labels(adds, names, lambda mid: tools.read(mid, "labels-sync"))

    list_history, list_ids = mcp_listers(call_mail_tool)
    mail = MailSync(list_history, list_ids, DbCursorStore(sessionmaker), triage, labels=label_changes)

    async def refresh_models(_: Mapping[str, Any]) -> None:
        await reload_providers()

    memory = MemoryStore(sessionmaker, embedder)
    chat_approval = approval.chat_extension(approvals)
    recall = MemoryReader(embedder)
    chat_procedures = procedures.chat_extension()
    # memory_search（#113）：結果是使用者確認過的記憶，算 trusted（不讓對話變成「讀過外部內容」）
    memory_search = MemorySearch(recall, sessionmaker)
    chat_memory = ChatExtension(rules=MEMORY_SEARCH_RULES, specs=MEMORY_SEARCH_SPECS, trusted=frozenset({"memory_search"}),
                                wrap=lambda caller, run: memory_search.wrap(caller, run.conversation_id, run.run_id))
    # 情節記憶（P6-5）：n8n F 每 15 分鐘呼叫 jobs/episodes；search_episodes 不算 trusted（摘要可能引用信件）
    # 實測：本地 4B 剛寫完摘要、還佔著記憶體時，Ollama 再載入 bge-m3 要約 64 秒；背景工作，逾時放寬到 180 秒
    episodes = EpisodeWriter(sessionmaker, meter, adapters, available, Embedder(timeout=180), memory, senders=senders,
                             trusted=chat_procedures.trusted | chat_memory.trusted, modes=store.modes,
                             pause_sensitive=os.environ.get("AGENT_SENSITIVE_POLICY") == "pause",
                             hermes=engine)  # 有 Hermes 就走 Hermes（#136），跟分類一樣
    episode_reader = EpisodeReader()
    search = EpisodeSearch(episode_reader, sessionmaker, recall.query_vector)
    chat_episodes = ChatExtension(rules=EPISODE_RULES, specs=EPISODE_SPECS, trusted=frozenset(),
                                  wrap=lambda caller, run: search.wrap(caller, run.conversation_id, run.run_id))

    routes = Routes(
        events={"email": mail.on_push},
        jobs={"mail_backfill": mail.backfill, "refresh_models": refresh_models, "episodes": episodes.run},
    )

    # 網頁對話（P4-1）：郵件模組提供系統提示與工具；每次執行開一個 MCP 連線，工具都經權限閘（用途 chat）
    @asynccontextmanager
    async def chat_tools():
        async with MAIL_TOOLS.client() as client:
            yield Gate(RULES, await list_specs(client), record=db_recorder(sessionmaker)), caller_for(client)

    probe = (hermes_probe.HermesMailProbe(require_secret("HERMES_API_KEY"))
             if os.environ.get("AGENT_HERMES_MAIL_TEST") == "1" else None)
    chat = ChatService(ChatDeps(sessionmaker=sessionmaker, meter=meter, adapters=adapters, available=available,
                                system=CHAT_SYSTEM, allowed=CHAT_TOOLS, tools=chat_tools, prepare=with_now,
                                config=store.chat_config, memory=memory, recall=recall, episodes=episode_reader,
                                senders=senders, approvals=approvals, hermes=probe, hermes_chat=engine,
                                extensions=[chat_procedures, chat_memory, chat_episodes, chat_approval]))

    # LINE 對話（#127–#131）：n8n D 轉來的訊息照網頁對話的方式交給 Hermes，經 notify-tools 回覆
    line = LineChat(chat, reply=notify_tools.line_reply, push=notify_tools.line_push, approvals=approvals)
    routes.events["line"] = line.on_event

    async def models() -> dict[str, Any]:
        items = await menu()
        cfg = await store.chat_config()
        payload = models_payload(items, available_models(items), cfg.modes)
        if probe is not None:
            payload["models"].append(hermes_probe.MENU_ITEM)
        if engine is not None:
            payload["models"].insert(0, hermes.MENU_ITEM)
            payload["default_model"] = hermes.SELECTION
        return {**payload, "capped": cfg.capped}

    async def recover() -> None:
        if n := await chat.recover():
            log.info("上次有 %d 個執行沒跑完，標成中斷", n)
        if os.environ.get("AGENT_RESTORE_MODE") != "1":
            try:  # #124：核准了還沒記成寄出的，先對帳再補寄
                if n := await approvals.recover():
                    log.info("上次有 %d 筆已核准的送審沒記成寄出，已對帳或補寄", n)
            except Exception:  # noqa: BLE001 — 不擋服務啟動
                log.exception("啟動時處理已核准的送審失敗")

    app = create_app(routes, require_secret("AGENT_EVENTS_HMAC_SECRET").encode(),
                     startup=[recover, *([hermes_server.start] if hermes_server else [])],
                     shutdown=[chat.hub.shutdown, *([hermes_server.stop] if hermes_server else [])])
    mount(app, chat, models, SettingsService(store, sessionmaker, menu, reload_providers), memory,
          rules=parse_rule, episodes=EpisodeAdmin(sessionmaker), approvals=approvals)
    app.include_router(feedback_router(procedures))
    app.include_router(paused_mail_router(sessionmaker))
    return app


def feedback_router(procedures: Procedures) -> APIRouter:
    """修正範例（#91）：記憶頁的列表、確認、不要、刪除（P6-6）。"""
    r = APIRouter(prefix="/api")

    @r.get("/feedback")
    async def items() -> dict[str, Any]:
        return {"items": await procedures.list_feedback()}

    @r.delete("/feedback/{feedback_id}", status_code=204)
    async def delete(feedback_id: int):
        if not await procedures.delete_feedback(feedback_id):
            return JSONResponse({"error": f"找不到修正 #{feedback_id}"}, status_code=404)
        return None

    @r.post("/feedback/{feedback_id}/{action}", status_code=204)
    async def act(feedback_id: int, action: str):
        actions = {"confirm": procedures.confirm_feedback, "reject": procedures.reject_feedback}
        if action not in actions:
            return JSONResponse({"error": f"沒有 {action} 這個動作"}, status_code=404)
        if not await actions[action](feedback_id):
            return JSONResponse({"error": f"找不到待確認的修正 #{feedback_id}"}, status_code=404)
        return None

    return r


def paused_mail_router(sessionmaker) -> APIRouter:
    r = APIRouter(prefix="/api/mail/paused")

    @r.get("")
    async def list_paused() -> dict[str, Any]:
        async with sessionmaker() as session:
            rows = (await session.scalars(select(EmailRecord).where(EmailRecord.status == "paused")
                                          .order_by(EmailRecord.created_at.desc()).limit(100))).all()
        return {"items": [{"message_id": row.message_id, "created_at": row.created_at.isoformat()}
                          for row in rows]}

    @r.post("/{message_id}/complete")
    async def complete(message_id: str):
        async with sessionmaker.begin() as session:
            changed = await session.execute(update(EmailRecord).where(
                EmailRecord.message_id == message_id, EmailRecord.status == "paused",
            ).values(status="manual", updated_at=func.now()).returning(EmailRecord.message_id))
            if changed.scalar_one_or_none() is None:
                return JSONResponse({"error": "找不到待手動處理的信件"}, status_code=404)
        return {"completed": True}

    return r


app = build()
