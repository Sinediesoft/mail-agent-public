"""網頁對話（P4-1，決策 #45、#46）：對話與訊息存資料庫，送出訊息＝在背景開始一次執行。

通用核心：系統提示、工具、用途白名單由模組在 app.py 注入，這裡不認識郵件。
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any
from uuid import uuid4

from sqlalchemy import delete, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from agent.core.approvals import ApprovalStore
from agent.core.approvals import view as approval_view
from agent.core.context import (
    ClearEdit,
    CompactEdit,
    ContextBudget,
    ContextEdit,
    apply_edit,
    budget_for,
    rough_tokens,
    snapshot_ratio,
)
from agent.core.episodes import EPISODE_INTRO, EpisodeReader, used_tainted
from agent.core.gate import Gate, ToolCaller, ToolRule
from agent.core import hermes
from agent.core.memory import (
    MEMORY_RULES,
    MEMORY_SPECS,
    MEMORY_TOOLS,
    TURN_INTRO,
    MemoryReader,
    MemoryStore,
    MemoryWriter,
    SenderRecall,
    injected,
    memory_block,
    reads_outside,
    recall_cap,
)
from agent.core.notes import NOTE_RULES, NOTE_SPECS, NOTE_TOOLS, Note, Notebook, notes_json
from agent.core.loop import (
    CHAT_LIMITS,
    Appended,
    ContextEdited,
    ContextMeasured,
    LoopEvent,
    RunDone,
    StepStart,
    ToolDone,
    run_agent,
)
from agent.core.runs import RunHandle, RunHub
from agent.core.settings import ChatConfig
from agent.modules.mail import hermes_probe
from agent.modules.mail.sensitive import sensitive_text_reason
from agent.db.tables import (
    Approval,
    ChatRun,
    ContextEditRecord,
    ContextSnapshot,
    Conversation,
    ConversationMessage,
    Episode,
    MemoryItem,
    MemoryUse,
    RegisteredModel,
    WorkNote,
)
from agent.providers.base import Adapter
from agent.providers.messages import (
    Message,
    StreamDone,
    TextBlock,
    TextDelta,
    ThinkingBlock,
    ThinkingDelta,
    ToolCallBlock,
    ToolCallEnd,
    ToolCallStart,
    ToolResultBlock,
    ToolSpec,
)
from agent.providers.routing import (
    DEFAULT_MODE,
    DEFAULT_MODES,
    ModelChoice,
    ModelKey,
    ModeSpec,
    NoModelAvailable,
    resolve,
)
from agent.providers.usage import UsageMeter, cost_usd

log = logging.getLogger("agent.chat")

TITLE_LIMIT = 40
UI_RESULT_LIMIT = 4000  # 工具結果給前端看的字數（模型看的是完整結果）
INTERRUPTED_RESULT = "（執行中斷，這個工具沒有執行）"
NO_REPLY = "（上一次沒有回覆）"
# 只有 Hermes 自己跑過的輪次會送給 Hermes：其他引擎讀過 範例求職平台 以外的信
HERMES_OMITTED = "\n\n這個對話有些訊息由另一個模型處理，沒有提供給你。使用者提到你看不到的內容時，照實說明，請使用者重述。"

Events = Callable[[], AbstractAsyncContextManager[AsyncIterator[LoopEvent]]]
ToolSession = Callable[[], AbstractAsyncContextManager[tuple[Gate, ToolCaller]]]


class NotFound(LookupError):
    pass


class Busy(RuntimeError):
    """這個對話已經有執行在跑。"""


class BadRequest(ValueError):
    pass


@dataclass(frozen=True)
class RunContext:
    conversation_id: str
    run_id: str
    writer: MemoryWriter  # 生效判斷與「這段對話讀過外部內容了沒」（#78）


@dataclass(frozen=True)
class ChatExtension:
    """模組加給對話的本機工具（例如郵件模組的分類規則與改分類，P6-4），只在有長期記憶時提供。
    wrap 在呼叫鏈裡位於記憶之內：自己處理的工具名稱攔下來，其他照樣往下傳。"""

    rules: Sequence[ToolRule]
    specs: Sequence[ToolSpec]
    trusted: frozenset[str]  # 不會帶回外部內容的工具：用過不算讀過外部內容
    wrap: Callable[[ToolCaller, RunContext], ToolCaller]

    @property
    def names(self) -> frozenset[str]:
        return frozenset(r.name for r in self.rules)


@dataclass
class ChatDeps:
    sessionmaker: async_sessionmaker[AsyncSession]
    meter: UsageMeter
    adapters: Mapping[str, Adapter]
    available: Callable[[], Awaitable[set[ModelKey]]]
    system: str
    allowed: Collection[str]
    tools: ToolSession
    prepare: Callable[[str], str] = lambda text: text  # 送給模型前加工使用者的話（例如加上現在時間）
    config: Callable[[], Awaitable[ChatConfig]] = lambda: _static_config()  # 設定頁的模式與上限，每次送出時讀
    now: Callable[[], datetime] = lambda: datetime.now(UTC)
    memory: MemoryStore | None = None  # 長期記憶（P6）；沒有就不給模型 memory_propose
    recall: MemoryReader | None = None  # 讀取長期記憶（P6-3）；沒有就不注入
    episodes: EpisodeReader | None = None  # 讀取情節（P6-5）；要和 recall 一起給（用同一個查詢向量）
    senders: Callable[[str, str], list[str]] = lambda tool, text: []  # 工具結果裡讀過全文的信的寄件人（#83）
    approvals: ApprovalStore | None = None  # 送審（P7-1）；有就每輪開頭附上送審狀態（#123）
    extensions: Sequence[ChatExtension] = ()
    hermes: hermes_probe.HermesMailProbe | None = None
    hermes_chat: hermes.HermesEngine | None = None  # 有就是新對話的預設引擎

    @property
    def trusted(self) -> frozenset[str]:
        return frozenset().union(*(e.trusted for e in self.extensions))


async def _static_config() -> ChatConfig:
    return ChatConfig(modes=DEFAULT_MODES, limits=CHAT_LIMITS, capped=False)


# ---- 顯示用的格式 ----

def ui_blocks(message: Message) -> list[dict[str, Any]]:
    """前端看的區塊：拿掉 provider_data（簽章等），工具結果截短。"""
    out: list[dict[str, Any]] = []
    for b in message.content:
        match b:
            case TextBlock(text=text):
                out.append({"type": "text", "text": text})
            case ThinkingBlock(text=text):
                if text:
                    out.append({"type": "thinking", "text": text})
            case ToolCallBlock(id=id, name=name, arguments=args):
                out.append({"type": "tool_call", "id": id, "name": name, "arguments": args})
            case ToolResultBlock(call_id=call_id, is_error=is_error, content=content):
                text = "".join(c.text for c in content if isinstance(c, TextBlock))
                out.append({"type": "tool_result", "call_id": call_id, "is_error": is_error, "text": _clip(text)})
    return out


def _clip(text: str) -> str:
    return text if len(text) <= UI_RESULT_LIMIT else text[:UI_RESULT_LIMIT] + f"…（共 {len(text)} 字）"


def ui_message(row: ConversationMessage) -> dict[str, Any]:
    message = Message.model_validate({"role": row.role, "content": row.content})
    blocks = [{"type": "text", "text": row.text}] if row.text is not None else ui_blocks(message)
    return {"id": row.id, "run_id": row.run_id, "role": row.role, "blocks": blocks}


def conversation_dict(c: Conversation, active_run: str | None = None) -> dict[str, Any]:
    return {"id": c.id, "title": c.title, "mode": c.mode, "model": c.model, "channel": c.channel,
            "updated_at": c.updated_at.isoformat(), "active_run": active_run}


def run_dict(r: ChatRun) -> dict[str, Any]:
    return {"id": r.id, "status": r.status, "stop": r.stop, "mode": r.mode, "provider": r.provider, "model": r.model,
            "steps": r.steps, "cost_usd": str(r.cost_usd), "error": r.error}


def models_payload(menu: list[Any], available: set[ModelKey], modes: Mapping[str, ModeSpec]) -> dict[str, Any]:
    """模式選單（企劃書 §09）：每個模式現在會用哪個模型；指定模型清單（未連線的帶 note，前端顯示灰色）。"""
    labels = {(m.provider, m.model_id): m.label for m in menu}
    out = []
    for mode_id in [*modes, "auto"]:
        try:
            c = resolve(mode_id, "chat", available, modes=modes)
            model = {"provider": c.provider, "model_id": c.model, "label": labels.get((c.provider, c.model), c.model),
                     "via": c.mode}
        except NoModelAvailable:
            model = None
        label = "🤖 自動" if mode_id == "auto" else modes[mode_id].label
        out.append({"id": mode_id, "label": label, "model": model, "available": model is not None})
    return {"default_mode": DEFAULT_MODE, "modes": out,
            "models": [m.model_dump() if hasattr(m, "model_dump") else m for m in menu]}


# ---- 對話歷史修補 ----

def repair(history: list[Message]) -> list[Message]:
    """被停止或中斷的執行會留下不完整的地方：工具呼叫沒有結果、使用者的話沒有回覆。
    整段歷史都補（不只尾巴），而且每次補法一樣——Claude 的思考區塊綁定它前面的對話內容，
    前段只要跟產生時不同，API 就拒絕（preserved thinking）。補的內容不寫回資料庫。"""
    out: list[Message] = []
    for i, message in enumerate(history):
        if message.role == "user" and out and out[-1].role == "user":
            out.append(Message(role="assistant", content=[TextBlock(text=NO_REPLY)]))
        out.append(message)
        nxt = history[i + 1] if i + 1 < len(history) else None
        if message.role == "assistant" and message.tool_calls and not (nxt and nxt.role == "user" and any(
                isinstance(b, ToolResultBlock) for b in nxt.content)):
            out.append(Message(role="user", content=[
                ToolResultBlock(call_id=c.id, content=[TextBlock(text=INTERRUPTED_RESULT)], is_error=True)
                for c in message.tool_calls
            ]))
    if out and out[-1].role == "user":
        out.append(Message(role="assistant", content=[TextBlock(text=NO_REPLY)]))
    return out


class ChatService:
    def __init__(self, deps: ChatDeps, hub: RunHub | None = None) -> None:
        self.deps = deps
        self.hub = hub or RunHub()
        self._starting: set[str] = set()

    # ---- 對話 ----

    def _check_selection(self, mode: str | None, model: str | None) -> None:
        if mode is not None and mode != "auto" and mode not in DEFAULT_MODES:
            raise BadRequest(f"沒有這個模式：{mode}")
        if model is not None and "/" not in model:
            raise BadRequest("model 要寫成 provider/model_id")

    async def list(self) -> list[dict[str, Any]]:
        async with self.deps.sessionmaker() as s:
            rows = (await s.scalars(select(Conversation).order_by(Conversation.updated_at.desc()).limit(200))).all()
        return [conversation_dict(c, self._active(c.id)) for c in rows]

    async def create(self, mode: str | None = None, model: str | None = None, *, channel: str = "web") -> dict[str, Any]:
        self._check_selection(mode, model)
        if mode is None and model is None and self.deps.hermes_chat is not None:
            model = hermes.SELECTION
        now = self.deps.now()
        c = Conversation(id=uuid4().hex, title="新對話", mode=mode or DEFAULT_MODE, model=model, channel=channel,
                         created_at=now, updated_at=now)
        async with self.deps.sessionmaker.begin() as s:
            s.add(c)
        return conversation_dict(c)

    async def get(self, conversation_id: str) -> dict[str, Any]:
        async with self.deps.sessionmaker() as s:
            c = await self._load(s, conversation_id)
            rows = (await s.scalars(select(ConversationMessage).where(ConversationMessage.conversation_id == conversation_id)
                                    .order_by(ConversationMessage.id))).all()
            runs = (await s.scalars(select(ChatRun).where(ChatRun.conversation_id == conversation_id)
                                    .order_by(ChatRun.started_at))).all()
        return {**conversation_dict(c, self._active(c.id)), "messages": [ui_message(r) for r in rows],
                "runs": [run_dict(r) for r in runs]}

    async def context(self, conversation_id: str) -> dict[str, Any]:
        """上下文檢視器（P5-5，決策 #57）：每一步送出的大小，以及每次清除／壓縮做了什麼。"""
        async with self.deps.sessionmaker() as s:
            await self._load(s, conversation_id)
            snaps = (await s.scalars(select(ContextSnapshot).join(ChatRun, ChatRun.id == ContextSnapshot.run_id)
                                     .where(ChatRun.conversation_id == conversation_id)
                                     .order_by(ContextSnapshot.id))).all()
            edits = (await s.scalars(select(ContextEditRecord).where(ContextEditRecord.conversation_id == conversation_id)
                                     .order_by(ContextEditRecord.id))).all()
            rows = (await s.scalars(select(ConversationMessage).where(
                ConversationMessage.conversation_id == conversation_id, ConversationMessage.role == "assistant"))).all()
            notes = await _notes(s, conversation_id)
            approvals = (await s.scalars(select(Approval).where(Approval.conversation_id == conversation_id)
                                         .order_by(Approval.id))).all()
            uses = (await s.execute(select(MemoryUse, MemoryItem.subject, MemoryItem.content, MemoryItem.status,
                                           Episode.summary, Episode.muted)
                                    .outerjoin(MemoryItem, MemoryItem.id == MemoryUse.memory_id)
                                    .outerjoin(Episode, Episode.id == MemoryUse.episode_id)
                                    .where(MemoryUse.conversation_id == conversation_id)
                                    .order_by(MemoryUse.id))).all()
        calls = {b["id"]: b for r in rows for b in r.content if b.get("type") == "tool_call"}

        def tool(call_id: str) -> dict[str, Any]:
            b = calls.get(call_id, {})
            return {"name": b.get("name", "?"), "arguments": b.get("arguments", {})}

        return {
            "steps": [{"run_id": x.run_id, "step": x.step, "provider": x.provider, "model": x.model,
                       "estimated": x.estimated_tokens, "actual": x.actual_tokens, "limit": x.limit_tokens,
                       "parts": x.parts} for x in snaps],
            "edits": [{"id": e.id, "run_id": e.run_id, "step": e.step, "kind": e.kind, "before": e.before_tokens,
                       "after": e.after_tokens, "freed": e.freed_tokens, "summary": e.summary,
                       "cleared": [tool(pair if isinstance(pair, str) else pair[0]) for pair in e.cleared]}
                      for e in edits],
            "notes": notes_json(notes),
            "approvals": [approval_view(a) for a in approvals],
            # 每次注入的記憶（決策 #86）與情節（P6-5，step -1 是 search_episodes 查到的）；已刪掉的內容是 None
            "memories": [{"run_id": u.run_id, "step": u.step, "call_id": u.call_id, "memory_id": u.memory_id,
                          "episode_id": u.episode_id, "reason": u.reason, "similarity": u.similarity,
                          "subject": subject, "content": content if u.episode_id is None else summary,
                          "status": status if u.episode_id is None else ("muted" if muted else None)}
                         for u, subject, content, status, summary, muted in uses],
        }

    async def update(self, conversation_id: str, *, title: str | None = None, mode: str | None = None,
                     model: str | None = None, clear_model: bool = False) -> dict[str, Any]:
        """選了模式或模型，從下一次執行開始生效（企劃書 §09）。clear_model＝取消指定模型、回到模式。"""
        self._check_selection(mode, model)
        async with self.deps.sessionmaker.begin() as s:
            c = await self._load(s, conversation_id)
            if title is not None:
                if not title.strip():
                    raise BadRequest("標題不能是空的")
                c.title = title.strip()[:200]
            if mode is not None:
                c.mode, c.model = mode, None
            if model is not None:
                c.model = model
            if clear_model:
                c.model = None
        return conversation_dict(c, self._active(c.id))

    async def delete(self, conversation_id: str) -> None:
        if self._active(conversation_id):
            raise Busy("對話還在執行，先停止再刪除")
        async with self.deps.sessionmaker.begin() as s:
            await self._load(s, conversation_id)
            await s.execute(delete(Conversation).where(Conversation.id == conversation_id))

    async def recover(self) -> int:
        """服務啟動時：上次還在跑的執行已經不在了，標成中斷。"""
        async with self.deps.sessionmaker.begin() as s:
            result = await s.execute(update(ChatRun).where(ChatRun.status == "running")
                                     .values(status="interrupted", finished_at=self.deps.now()))
        return result.rowcount or 0

    def _active(self, conversation_id: str) -> str | None:
        handle = self.hub.active(conversation_id)
        return handle.id if handle else None

    async def _load(self, s: AsyncSession, conversation_id: str) -> Conversation:
        c = await s.get(Conversation, conversation_id)
        if c is None:
            raise NotFound(conversation_id)
        return c

    # ---- 模型選擇 ----

    @staticmethod
    def _effort_for(modes: Mapping[str, ModeSpec], provider: str, model: str):
        for spec in modes.values():
            if (provider, model) in spec.candidates:
                return spec.effort
        return None

    async def choose(self, c: Conversation, cfg: ChatConfig) -> ModelChoice:
        """本月費用到上限時一律用快速模式（企劃書 §17），指定的模型也不用。"""
        if c.model == hermes_probe.SELECTION:
            raise BadRequest("這個環境目前無法使用 Hermes 合成查信。")
        available = await self.deps.available()
        if cfg.capped:
            try:
                return resolve("fast", "chat", available, modes=cfg.modes)
            except NoModelAvailable as exc:
                raise BadRequest(f"本月費用已達上限，只能用快速模式，但{exc}") from exc
        if c.model:
            provider, _, model = c.model.partition("/")
            if (provider, model) not in available:
                raise BadRequest(f"指定的模型 {c.model} 目前不能用（未連線或已下架）")
            return ModelChoice(provider=provider, model=model, effort=self._effort_for(cfg.modes, provider, model))
        try:
            return resolve(c.mode, "chat", available, modes=cfg.modes)
        except NoModelAvailable as exc:
            raise BadRequest(str(exc)) from exc

    # ---- 執行 ----

    async def send(self, conversation_id: str, text: str) -> dict[str, Any]:
        text = text.strip()
        if not text:
            raise BadRequest("訊息不能是空的")
        if conversation_id in self._starting or self._active(conversation_id):
            raise Busy("這個對話還在執行，等它結束或先按停止")
        self._starting.add(conversation_id)
        try:
            if probe := self.deps.hermes:
                async with self.deps.sessionmaker.begin() as s:
                    c = await self._load(s, conversation_id)
                    if c.model == hermes_probe.SELECTION:
                        if text not in hermes_probe.COMMANDS:
                            raise BadRequest("請選擇「查一般測試信」或「查敏感測試信」。")
                        run_id = uuid4().hex
                        now = self.deps.now()
                        s.add(ConversationMessage(conversation_id=c.id, run_id=run_id, role="user", text=text,
                                                  content=Message.user(text).model_dump(mode="json")["content"],
                                                  created_at=now))
                        s.add(ChatRun(id=run_id, conversation_id=c.id, status="running", provider=hermes_probe.PROVIDER,
                                      model=hermes_probe.MODEL, started_at=now))
                        if c.title == "新對話":
                            c.title = text
                        c.updated_at = now
                if c.model == hermes_probe.SELECTION:
                    self.hub.start(run_id, conversation_id, lambda h: self._run_probe(h, probe, text))
                    return {"run_id": run_id, "provider": hermes_probe.PROVIDER, "model": hermes_probe.MODEL,
                            "mode": None, "capped": False}
            if engine := self.deps.hermes_chat:
                async with self.deps.sessionmaker() as s:
                    model = (await self._load(s, conversation_id)).model
                if model == hermes.SELECTION:
                    return await self._send_hermes(engine, conversation_id, text)
            return await self._send_regular(conversation_id, text)
        finally:
            self._starting.discard(conversation_id)

    async def _run_probe(self, handle: RunHandle, probe: hermes_probe.HermesMailProbe, text: str) -> None:
        handle.emit("run_start", {"run_id": handle.id, "text": text, "provider": hermes_probe.PROVIDER,
                                  "model": hermes_probe.MODEL, "mode": None})
        handle.emit("step", {"step": 1})
        try:
            result = await probe.read(text, handle.id)
            if result is not None:
                handle.emit("text", {"text": result})
            await self._finish(handle, "done", "sensitive" if result is None else "done", 1, Decimal(0), None,
                               reply=result)
        except asyncio.CancelledError:
            await self._stopped(handle, "", 1, Decimal(0), [], [])
            return
        except Exception as exc:
            log.warning("Hermes rehearsal %s failed (%s)", handle.id, type(exc).__name__)
            await self._finish(handle, "error", "error", 1, Decimal(0), "Hermes 查信測試失敗，請稍後重試。")

    async def _send_hermes(self, engine: hermes.HermesEngine, conversation_id: str, text: str) -> dict[str, Any]:
        """記憶、情節、送審狀態都不附：內容可能來自 範例求職平台 以外的信。"""
        run_id, now = uuid4().hex, self.deps.now()
        choice = ModelChoice(provider=hermes.PROVIDER, model=hermes.MODEL)
        if not await engine.acquire(run_id):
            raise Busy("Hermes 正在處理另一個對話，等它結束或先按停止")
        try:
            async with self.deps.sessionmaker.begin() as s:
                c = await self._load(s, conversation_id)
                rows = (await s.execute(
                    select(ConversationMessage, ChatRun.provider, ChatRun.stop)
                    .outerjoin(ChatRun, ChatRun.id == ConversationMessage.run_id)
                    .where(ConversationMessage.conversation_id == conversation_id)
                    .order_by(ConversationMessage.id))).all()
                # 因敏感內容暫停的那輪沒送出過，之後也不送，對話才能繼續
                history = [Message.model_validate({"role": r.role, "content": r.content}) for r, provider, stop in rows
                           if provider == hermes.PROVIDER and stop != "sensitive"]
                note = HERMES_OMITTED if any(provider != hermes.PROVIDER for _, provider, _ in rows) else ""
                user = Message.user(self.deps.prepare(text))
                s.add(ConversationMessage(conversation_id=c.id, run_id=run_id, role="user",
                                          content=user.model_dump(mode="json")["content"], text=text, created_at=now))
                s.add(ChatRun(id=run_id, conversation_id=c.id, status="running", provider=choice.provider,
                              model=choice.model, started_at=now))
                if not rows and c.title == "新對話":
                    c.title = " ".join(text.split())[:TITLE_LIMIT]
                c.updated_at = now
            messages = [*repair(hermes.text_turns(history)), user]
            self.hub.start(run_id, conversation_id, lambda h: self._run(
                h, choice, text, lambda: engine.events(self.deps.meter, messages, note=note)))
        except BaseException:
            engine.release()
            raise
        return {"run_id": run_id, "provider": choice.provider, "model": choice.model, "mode": None, "capped": False}

    async def _send_regular(self, conversation_id: str, text: str) -> dict[str, Any]:
        run_id = uuid4().hex
        now = self.deps.now()
        cfg = await self.deps.config()
        recall = self.deps.recall
        vector = await recall.query_vector(text) if recall is not None else None  # 嵌入不放在交易裡
        async with self.deps.sessionmaker.begin() as s:
            c = await self._load(s, conversation_id)
            choice = await self.choose(c, cfg)
            window = await s.scalar(select(RegisteredModel.context_window).where(
                RegisteredModel.provider == choice.provider, RegisteredModel.model_id == choice.model))
            budget = budget_for(choice.provider, choice.model, window)
            ratio = await _last_ratio(s, c.id, choice)
            rows = (await s.scalars(select(ConversationMessage).where(ConversationMessage.conversation_id == conversation_id)
                                    .order_by(ConversationMessage.id))).all()
            history = repair([Message.model_validate({"role": r.role, "content": r.content}) for r in rows])
            for e in (await s.scalars(select(ContextEditRecord).where(ContextEditRecord.conversation_id == c.id)
                                      .order_by(ContextEditRecord.id))).all():
                history = apply_edit(history, _edit_from_record(e))
            prompt = self.deps.prepare(text)
            recalled, episodes, skip, cap = [], [], injected(history), recall_cap(budget.input_limit)
            if recall is not None:  # 決策 #83–#85：記憶區塊放在這輪使用者訊息前面，已在上下文裡的不重複
                try:
                    async with s.begin_nested():
                        recalled = await recall.recall(s, text, vector, skip=skip, cap=cap)
                except Exception:  # noqa: BLE001 — 記憶出錯不擋對話
                    log.exception("取長期記憶失敗，這輪不注入")
            if recall is not None and self.deps.episodes is not None:  # 決策 #93：和記憶共用額度，記憶優先
                try:
                    async with s.begin_nested():
                        episodes = await self.deps.episodes.recall(
                            s, text, vector, exclude=c.id, skip=skip,
                            cap=cap - sum(rough_tokens(r.line) for r in recalled))
                except Exception:  # noqa: BLE001
                    log.exception("取情節失敗，這輪不注入")
            status_block = None
            if self.deps.approvals is not None:  # 決策 #123：送審狀態放在記憶前面
                try:
                    async with s.begin_nested():
                        status_block = await self.deps.approvals.turn_block(s, c.id)
                except Exception:  # noqa: BLE001 — 出錯不擋對話
                    log.exception("取送審狀態失敗，這輪不附")
            blocks = ([status_block] if status_block else []) + (
                [memory_block(TURN_INTRO, recalled)] if recalled else []) + (
                [memory_block(EPISODE_INTRO, episodes)] if episodes else [])
            user = Message.user("\n\n".join([*blocks, prompt]))
            s.add(ConversationMessage(conversation_id=c.id, run_id=run_id, role="user",
                                      content=user.model_dump(mode="json")["content"], text=text, created_at=now))
            s.add(ChatRun(id=run_id, conversation_id=c.id, status="running", mode=choice.mode, provider=choice.provider,
                          model=choice.model, started_at=now))
            if recall is not None and recalled:
                await s.flush()
                await recall.record(s, recalled, conversation_id=c.id, run_id=run_id, step=0)
            if self.deps.episodes is not None and episodes:
                await s.flush()
                await self.deps.episodes.record(s, episodes, conversation_id=c.id, run_id=run_id, step=0)
            # 帶進過來源讀過外部內容的情節，就算讀過外部內容（#78）；這輪剛帶的也算
            episode_tainted = self.deps.episodes is not None and await used_tainted(s, c.id)
            if not rows and c.title == "新對話":
                c.title = " ".join(text.split())[:TITLE_LIMIT]
            c.updated_at = now
        # 決策 #78：用資料庫裡的原始訊息判斷（清除、壓縮過的歷史看不到早先讀過的信）
        tainted = episode_tainted or reads_outside((b["name"] for r in rows if r.role == "assistant"
                                                    for b in r.content if b.get("type") == "tool_call"),
                                                   self.deps.trusted)
        self.hub.start(run_id, conversation_id,
                       lambda h: self._run(h, choice, text, lambda: self._agent_events(
                           h, choice, budget, ratio, [*history, user], text, cfg, tainted)))
        return {"run_id": run_id, "provider": choice.provider, "model": choice.model, "mode": choice.mode,
                "capped": cfg.capped}

    def stop(self, run_id: str) -> bool:
        return self.hub.stop(run_id)

    def events(self, run_id: str, after: int = 0) -> AsyncIterator:
        return self.hub.subscribe(run_id, after)

    async def _save(self, handle: RunHandle, message: Message) -> None:
        async with self.deps.sessionmaker.begin() as s:
            s.add(ConversationMessage(conversation_id=handle.conversation_id, run_id=handle.id, role=message.role,
                                      content=message.model_dump(mode="json")["content"], created_at=self.deps.now()))

    async def _snapshot(self, handle: RunHandle, choice: ModelChoice, m: ContextMeasured) -> None:
        async with self.deps.sessionmaker.begin() as s:
            s.add(ContextSnapshot(run_id=handle.id, step=m.step, provider=choice.provider, model=choice.model,
                                  estimated_tokens=m.estimated, actual_tokens=m.actual, limit_tokens=m.limit,
                                  parts=m.parts, created_at=self.deps.now()))

    async def _edited(self, handle: RunHandle, ce: ContextEdited) -> None:
        async with self.deps.sessionmaker.begin() as s:
            e = ce.edit
            s.add(ContextEditRecord(
                conversation_id=handle.conversation_id, run_id=handle.id, step=ce.step,
                kind="compact" if isinstance(e, CompactEdit) else "clear",
                cleared=[list(pair) for pair in e.cleared] if isinstance(e, ClearEdit) else [],
                summary=e.summary if isinstance(e, CompactEdit) else None,
                keep_from=e.keep_from if isinstance(e, CompactEdit) else None,
                thinking_upto=e.thinking_upto, freed_tokens=e.freed_tokens, before_tokens=ce.before,
                after_tokens=ce.after, created_at=self.deps.now()))

    async def _notebook(self, conversation_id: str) -> Notebook:
        async with self.deps.sessionmaker() as s:
            notes = await _notes(s, conversation_id)

        async def save(written: list[Note], removed: list[str]) -> None:
            async with self.deps.sessionmaker.begin() as s:
                if removed:
                    await s.execute(delete(WorkNote).where(WorkNote.conversation_id == conversation_id,
                                                           WorkNote.key.in_(removed)))
                for n in written:
                    row = {"conversation_id": conversation_id, "key": n.key, "note": n.text, "updated_at": n.updated_at}
                    await s.execute(insert(WorkNote).values(row).on_conflict_do_update(
                        index_elements=[WorkNote.conversation_id, WorkNote.key],
                        set_={"note": n.text, "updated_at": n.updated_at}))

        return Notebook(notes, save, now=self.deps.now)

    async def _finish(self, handle: RunHandle, status: str, stop: str | None, steps: int, cost: Decimal,
                      error: str | None, *, reply: str | None = None) -> None:
        now = self.deps.now()
        async with self.deps.sessionmaker.begin() as s:
            if reply is not None:
                message = Message(role="assistant", content=[TextBlock(text=reply)])
                s.add(ConversationMessage(conversation_id=handle.conversation_id, run_id=handle.id,
                                          role=message.role, content=message.model_dump(mode="json")["content"],
                                          created_at=now))
            await s.execute(update(ChatRun).where(ChatRun.id == handle.id).values(
                status=status, stop=stop, steps=steps, cost_usd=cost, error=error, finished_at=now))
            await s.execute(update(Conversation).where(Conversation.id == handle.conversation_id).values(updated_at=now))
        handle.emit("run_done", {"status": status, "stop": stop, "steps": steps, "cost_usd": str(cost), "error": error})

    @asynccontextmanager
    async def _agent_events(self, handle: RunHandle, choice: ModelChoice, budget: ContextBudget, ratio: float,
                            messages: list[Message], text: str, cfg: ChatConfig,
                            tainted: bool = True) -> AsyncIterator[AsyncIterator[LoopEvent]]:
        """Python 引擎：接好工具、筆記、記憶，開始 run_agent。"""
        d = self.deps
        adapter = d.adapters.get(choice.provider)
        if adapter is None:
            raise BadRequest(f"{choice.provider} 沒有設定金鑰")
        notebook = await self._notebook(handle.conversation_id)
        rules, specs, allowed = [*NOTE_RULES], [*NOTE_SPECS], frozenset(d.allowed) | NOTE_TOOLS
        wrap: Callable[[ToolCaller], ToolCaller] = notebook.wrap
        if d.memory is not None:
            writer = MemoryWriter(d.memory, conversation_id=handle.conversation_id, user_text=text, tainted=tainted,
                                  trusted=d.trusted)
            rules, specs, allowed = [*rules, *MEMORY_RULES], [*specs, *MEMORY_SPECS], allowed | MEMORY_TOOLS
            run = RunContext(handle.conversation_id, handle.id, writer)
            inner: Callable[[ToolCaller], ToolCaller] = notebook.wrap
            for ext in d.extensions:
                rules, specs, allowed = [*rules, *ext.rules], [*specs, *ext.specs], allowed | ext.names
                inner = lambda c, ext=ext, prev=inner: ext.wrap(prev(c), run)  # noqa: E731
            wrap = lambda c, inner=inner: writer.wrap(inner(c))  # noqa: E731
        annotate = None
        if d.recall is not None:
            annotate = SenderRecall(d.recall, d.sessionmaker, senders=d.senders, skip=injected(messages),
                                    cap=recall_cap(budget.input_limit), conversation_id=handle.conversation_id,
                                    run_id=handle.id).annotate
        async with d.tools() as (gate, caller):
            yield run_agent(meter=d.meter, adapter=adapter, choice=choice, purpose="chat", system=d.system,
                            messages=messages, gate=gate.with_local(rules, specs), allowed=allowed,
                            caller=wrap(caller), limits=cfg.limits, run_id=handle.id, budget=budget,
                            context_ratio=ratio, notebook=notebook, now=d.now, annotate=annotate,
                            outbound_guard=(lambda items: sensitive_text_reason(
                                "\n".join(str(m.model_dump()) for m in items)) is None)
                            if os.environ.get("AGENT_SENSITIVE_POLICY") == "pause" else None)

    async def _run(self, handle: RunHandle, choice: ModelChoice, text: str, open_events: Events) -> None:
        """把引擎的事件存進資料庫、推給前端；兩種引擎共用。"""
        handle.emit("run_start", {"run_id": handle.id, "text": text, "mode": choice.mode,
                                  "provider": choice.provider, "model": choice.model})
        partial, steps, done, spent = "", 0, None, Decimal(0)
        pending: list[ToolCallBlock] = []  # 這一步模型要求、但結果還沒整批存進資料庫的工具呼叫
        finished: list[ToolResultBlock] = []
        try:
            async with open_events() as events:
                async for ev in events:
                    match ev:
                        case StepStart(step=step):
                            steps, partial = step, ""
                            handle.emit("step", {"step": step})
                        case TextDelta(text=t):
                            partial += t
                            handle.emit("text", {"text": t})
                        case ThinkingDelta(text=t):
                            handle.emit("thinking", {"text": t})
                        case ToolCallStart(id=id, name=name):
                            handle.emit("tool_call_start", {"id": id, "name": name})
                        case ToolCallEnd(call=call):
                            handle.emit("tool_call", {"id": call.id, "name": call.name, "arguments": call.arguments})
                        case StreamDone(response=r):
                            u = r.usage
                            step_cost = cost_usd(choice.provider, choice.model, u, self.deps.now()) or Decimal(0)
                            spent += step_cost
                            handle.emit("usage", {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
                                                  "cache_read_tokens": u.cache_read_tokens,
                                                  "cache_write_tokens": u.cache_write_tokens,
                                                  "cost_usd": str(step_cost)})
                        case ToolDone(result=result):
                            finished.append(result)
                            text_out = "".join(c.text for c in result.content if isinstance(c, TextBlock))
                            handle.emit("tool_result", {"call_id": result.call_id, "is_error": result.is_error,
                                                        "text": _clip(text_out)})
                        case ContextMeasured() as cm:
                            await self._snapshot(handle, choice, cm)
                            handle.emit("context", {"step": cm.step, "estimated": cm.estimated, "actual": cm.actual,
                                                    "limit": cm.limit, "parts": cm.parts})
                        case ContextEdited() as ce:
                            await self._edited(handle, ce)
                            handle.emit("context_edit", {
                                "step": ce.step, "kind": "compact" if isinstance(ce.edit, CompactEdit) else "clear",
                                "cleared": len(ce.edit.cleared) if isinstance(ce.edit, ClearEdit) else 0,
                                "before": ce.before, "after": ce.after})
                        case Appended(message=m):
                            await self._save(handle, m)
                            partial = ""
                            pending, finished = (m.tool_calls, []) if m.role == "assistant" else ([], [])
                        case RunDone():
                            done = ev
        except asyncio.CancelledError:
            await self._stopped(handle, partial, steps, spent, pending, finished)
            return
        except BaseException as exc:  # MCP 連線的錯誤會包成 ExceptionGroup
            if handle.stopping or _cancelled(exc):
                await self._stopped(handle, partial, steps, spent, pending, finished)
                return
            log.exception("執行 %s 失敗", handle.id)
            await self._finish(handle, "error", "error", steps, spent, f"{type(exc).__name__}: {exc}"[:500])
            return
        assert done is not None
        status = "error" if done.stop == "error" else "done"
        await self._finish(handle, status, done.stop, done.steps, done.cost_usd, done.error)

    async def _stopped(self, handle: RunHandle, partial: str, steps: int, spent: Decimal,
                       pending: list[ToolCallBlock], finished: list[ToolResultBlock]) -> None:
        """使用者按停止（或服務關閉）：已跑完的工具結果照存（沒跑的標中斷），已經串出來的文字存成一則回覆，
        執行標成 stopped／interrupted。spent 只算完成的步驟；被打斷那一步的費用 usage_log 也記不到（串流沒有結束）。"""
        if pending:
            done_ids = {r.call_id for r in finished}
            await self._save(handle, Message(role="user", content=[*finished, *(
                ToolResultBlock(call_id=c.id, content=[TextBlock(text=INTERRUPTED_RESULT)], is_error=True)
                for c in pending if c.id not in done_ids)]))
        if partial.strip():
            await self._save(handle, Message(role="assistant", content=[TextBlock(text=partial + "\n\n（已停止）")]))
        await self._finish(handle, "stopped" if handle.stopping else "interrupted", None, steps, spent, None)


def _edit_from_record(e: ContextEditRecord) -> ContextEdit:
    if e.kind == "compact":
        assert e.summary is not None and e.keep_from is not None
        return CompactEdit(summary=e.summary, keep_from=e.keep_from, thinking_upto=e.thinking_upto,
                           freed_tokens=e.freed_tokens)
    # 早期紀錄只存工具呼叫 ID（P5-3 改措辭前），替代文字用現在的算
    cleared = tuple((c, None) if isinstance(c, str) else (c[0], c[1]) for c in e.cleared)
    return ClearEdit(cleared=cleared, thinking_upto=e.thinking_upto, freed_tokens=e.freed_tokens)


async def _notes(s: AsyncSession, conversation_id: str) -> list[Note]:
    rows = (await s.scalars(select(WorkNote).where(WorkNote.conversation_id == conversation_id)
                            .order_by(WorkNote.updated_at, WorkNote.key))).all()
    return [Note(r.key, r.note, r.updated_at) for r in rows]


async def _last_ratio(s: AsyncSession, conversation_id: str, choice: ModelChoice) -> float:
    """新一輪第一步的估算比例：同一段對話裡同一家最近一步的「實際／粗估」，沒有就找同一個模型最近一步。
    實測（P5-1）沒有這個起點時，Claude 每一輪第一步都低估約 35%。"""
    latest = select(ContextSnapshot.actual_tokens, ContextSnapshot.parts).order_by(ContextSnapshot.id.desc()).limit(1)
    row = (await s.execute(latest.join(ChatRun, ChatRun.id == ContextSnapshot.run_id).where(
        ChatRun.conversation_id == conversation_id, ContextSnapshot.provider == choice.provider))).first()
    if row is None:
        row = (await s.execute(latest.where(ContextSnapshot.provider == choice.provider,
                                            ContextSnapshot.model == choice.model))).first()
    return snapshot_ratio(*row) if row else 1.0


def _cancelled(exc: BaseException) -> bool:
    if isinstance(exc, asyncio.CancelledError):
        return True
    if isinstance(exc, BaseExceptionGroup):
        return exc.subgroup(asyncio.CancelledError) is not None
    return False
