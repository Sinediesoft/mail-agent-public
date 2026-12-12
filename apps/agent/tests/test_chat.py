"""P4-1：網頁對話（對話歷史修補、執行中心的重播與停止、本機限定、對話服務接真實資料庫後 rollback）。"""

import asyncio
import itertools
import json
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta

import httpx2
import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker

from agent.core.api import is_local_request, mount
from agent.core.chat import (
    INTERRUPTED_RESULT,
    NO_REPLY,
    BadRequest,
    Busy,
    ChatDeps,
    ChatService,
    models_payload,
    repair,
)
from agent.core.gate import Gate
from agent.core.runs import RunHub
from agent.db.engine import make_engine
from agent.modules.mail.tools import CHAT_TOOLS, RULES
from agent.providers.messages import Message, StreamDone, TextBlock, TextDelta, ToolCallBlock, ToolResultBlock
from agent.providers.registry import MenuItem
from agent.providers.routing import DEFAULT_MODES
from tests.test_gate import MID, endpoint_specs
from tests.test_loop import PassMeter, ScriptedAdapter, call, reply
from tests.test_triage import needs_db

NOW = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)
HAIKU = ("anthropic", "claude-haiku-5-5")


# ---- 純函式 ----

def test_repair_fills_unfinished_tool_calls_and_missing_reply():
    asked = Message(role="assistant", content=[ToolCallBlock(id="t1", name="search_emails", arguments={})])
    fixed = repair([Message.user("找信"), asked])
    assert fixed[-2].content[0] == ToolResultBlock(call_id="t1", content=[TextBlock(text=INTERRUPTED_RESULT)], is_error=True)
    assert fixed[-1].text == NO_REPLY  # 補了結果之後尾巴是 user，再補一則空回覆
    assert repair([Message.user("嗨")])[-1].text == NO_REPLY
    ok = [Message.user("嗨"), Message(role="assistant", content=[TextBlock(text="你好")])]
    assert repair(ok) == ok


def test_repair_is_stable_as_history_grows():
    """每輪送出的是 repair(已存的歷史)＋新訊息；之後每一輪送出的前段都要跟它一樣（思考區塊綁定前文）。"""
    a = lambda t: Message(role="assistant", content=[TextBlock(text=t)])  # noqa: E731
    asked = Message(role="assistant", content=[ToolCallBlock(id="t1", name="search_emails", arguments={})])
    stored = [Message.user("一"), asked, Message.user("二（上一輪在工具呼叫後被停止）")]
    sent = []
    for n, reply_text in enumerate(["回三", None, "回五"], start=3):
        user = Message.user(str(n))
        sent.append([*repair(stored), user])
        stored = [*stored, user] + ([a(reply_text)] if reply_text else [])  # None＝這輪也被停止，沒有回覆
    for earlier, later in zip(sent, sent[1:]):
        assert later[: len(earlier)] == earlier
    roles = [m.role for m in sent[-1]]
    assert all(x != y for x, y in zip(roles, roles[1:])) and roles[0] == roles[-1] == "user"


@pytest.mark.parametrize("headers, blocked", [
    ({"host": "127.0.0.1:8100"}, False),
    ({"host": "127.0.0.1:8100", "x-forwarded-host": "localhost:3000", "origin": "http://localhost:3000"}, False),
    ({"host": "[::1]:8100"}, False),
    ({"host": "127.0.0.1:8100", "origin": "https://evil.example"}, True),
    ({"host": "evil.example:8100"}, True),  # DNS rebinding
    ({"host": "127.0.0.1:8100", "x-forwarded-host": "evil.example"}, True),
    ({"host": "127.0.0.1:8100", "origin": "null"}, True),
])
def test_only_local_requests(headers, blocked):
    assert (is_local_request(headers) is not None) == blocked


def test_api_allows_configured_container_host(monkeypatch):
    monkeypatch.setenv("AGENT_API_ALLOWED_HOSTS", "agent,web")
    assert is_local_request({"host": "agent:8100", "x-forwarded-host": "web:3000",
                             "origin": "http://localhost:3000"}) is None
    assert is_local_request({"host": "unknown:8100"}) is not None


def test_models_payload_marks_unavailable_modes():
    menu = [MenuItem(provider="anthropic", model_id="claude-haiku-5-5", label="Claude Haiku 5.5", selectable=True),
            MenuItem(provider="anthropic", model_id="claude-opus-5-5", label="Claude Opus 5.5", selectable=False, note="未連線")]
    p = models_payload(menu, {HAIKU}, DEFAULT_MODES)
    modes = {m["id"]: m for m in p["modes"]}
    assert modes["fast"]["model"]["label"] == "Claude Haiku 5.5" and modes["fast"]["available"]
    assert not modes["balanced"]["available"] and not modes["local"]["available"]
    assert modes["auto"]["model"] is None  # 自動→對話用平衡，平衡沒有可用模型
    assert p["models"][1]["note"] == "未連線"


# ---- 執行中心 ----

def test_hub_replays_from_any_point_and_stops():
    async def go():
        hub = RunHub(keep_seconds=60)
        gate = asyncio.Event()

        async def body(h):
            h.emit("a", {"n": 1})
            h.emit("b", {"n": 2})
            try:
                await gate.wait()
            except asyncio.CancelledError:
                h.emit("stopped", {"by_user": h.stopping})

        h = hub.start("r1", "c1", body)
        await asyncio.sleep(0)
        assert hub.active("c1") is h
        seen = []

        async def watch():
            async for e in hub.subscribe("r1", after=1, heartbeat=0.05):
                seen.append(e.type if e else "ping")

        watcher = asyncio.create_task(watch())
        await asyncio.sleep(0.12)
        assert hub.stop("r1") and not hub.stop("nope")
        await watcher
        assert seen[0] == "b" and "ping" in seen and seen[-1] == "stopped"
        assert hub.active("c1") is None and h.events[-1].data == {"by_user": True}
        with pytest.raises(KeyError):
            await anext(hub.subscribe("nope"))

    asyncio.run(go())


# ---- 對話服務（真實資料庫，交易最後 rollback） ----

class BlockingAdapter:
    """串出一段文字後卡住，用來測停止。"""

    provider = "anthropic"

    async def stream(self, **kwargs):
        yield TextDelta(text="正在找")
        await asyncio.sleep(30)
        yield StreamDone(response=reply(TextBlock(text="不會到這裡"), stop="end_turn"))


def ticking(start=NOW):
    """每次呼叫往後一微秒。對話的執行依 started_at 排序，固定時鐘會讓前後兩次執行同時開始、順序不定。"""
    n = itertools.count()
    return lambda: start + timedelta(microseconds=next(n))


def service(maker, adapter, available=frozenset({HAIKU})):
    calls = []

    @asynccontextmanager
    async def tools():
        async def record(r):
            pass

        async def caller(name, args):
            calls.append(name)
            return json.dumps({"messages": [{"id": MID, "threadId": MID}], "resultSizeEstimate": 1})

        yield Gate(RULES, endpoint_specs(), record=record), caller

    async def avail():
        return set(available)

    deps = ChatDeps(sessionmaker=maker, meter=PassMeter(), adapters={"anthropic": adapter}, available=avail,
                    system="系統", allowed=CHAT_TOOLS, tools=tools, prepare=lambda t: f"[時間]{t}", now=ticking())
    return ChatService(deps, RunHub(keep_seconds=60)), calls


def with_db(test):
    async def go():
        engine = make_engine()
        async with engine.connect() as conn:
            trans = await conn.begin()
            maker = async_sessionmaker(bind=conn, expire_on_commit=False, join_transaction_mode="create_savepoint")
            try:
                return await test(maker)
            finally:
                await trans.rollback()
                await engine.dispose()

    return asyncio.run(go())


async def wait_done(chat, run_id):
    while not chat.hub.get(run_id).done:
        await asyncio.sleep(0.01)


@needs_db
def test_send_runs_tools_and_saves_every_step():
    async def test(maker):
        adapter = ScriptedAdapter([
            reply(call("search_emails", {"query": "from:boss", "max_results": 5})),
            reply(TextBlock(text="老闆寄了 1 封信"), stop="end_turn"),
        ])
        chat, calls = service(maker, adapter)
        c = await chat.create("fast")
        started = await chat.send(c["id"], "  老闆最近寄了什麼？ ")
        assert started["model"] == "claude-haiku-5-5" and started["mode"] == "fast"
        with pytest.raises(Busy):
            await chat.send(c["id"], "再一次")
        await wait_done(chat, started["run_id"])

        got = await chat.get(c["id"])
        assert got["title"] == "老闆最近寄了什麼？" and calls == ["search_emails"] and got["active_run"] is None
        roles = [(m["role"], [b["type"] for b in m["blocks"]]) for m in got["messages"]]
        assert roles == [("user", ["text"]), ("assistant", ["tool_call"]), ("user", ["tool_result"]), ("assistant", ["text"])]
        assert got["messages"][0]["blocks"][0]["text"] == "老闆最近寄了什麼？"  # 顯示使用者打的字，不是加了時間的版本
        assert got["runs"][0]["status"] == "done" and got["runs"][0]["steps"] == 2
        types = [e.type for e in chat.hub.get(started["run_id"]).events]
        assert types[0] == "run_start" and types[-1] == "run_done" and "tool_result" in types and "text" in types

        # 第二輪：歷史照原樣送回（模型看到加了時間的版本）
        adapter.responses = [reply(TextBlock(text="好"), stop="end_turn")]
        second = await chat.send(c["id"], "謝謝")
        await wait_done(chat, second["run_id"])
        assert adapter.seen[-1][0] == 5

    with_db(test)


@needs_db
def test_stop_keeps_partial_text_and_next_turn_still_valid():
    async def test(maker):
        chat, _ = service(maker, BlockingAdapter())
        c = await chat.create("fast")
        run = await chat.send(c["id"], "找信")
        while not any(e.type == "text" for e in chat.hub.get(run["run_id"]).events):
            await asyncio.sleep(0.01)
        assert chat.stop(run["run_id"])
        await wait_done(chat, run["run_id"])
        got = await chat.get(c["id"])
        assert got["runs"][0]["status"] == "stopped"
        assert got["messages"][-1]["blocks"][0]["text"].startswith("正在找") and "已停止" in got["messages"][-1]["blocks"][0]["text"]

        chat.deps.adapters["anthropic"] = ScriptedAdapter([reply(TextBlock(text="繼續"), stop="end_turn")])
        nxt = await chat.send(c["id"], "繼續")
        await wait_done(chat, nxt["run_id"])
        assert (await chat.get(c["id"]))["runs"][-1]["status"] == "done"

    with_db(test)


@needs_db
def test_model_selection_and_errors():
    async def test(maker):
        chat, _ = service(maker, ScriptedAdapter([reply(TextBlock(text="hi"), stop="end_turn")]))
        c = await chat.create("balanced")
        with pytest.raises(BadRequest, match="沒有可用的模型"):
            await chat.send(c["id"], "嗨")  # 平衡模式的模型都不在可用清單
        await chat.update(c["id"], model="anthropic/claude-opus-5-5")
        with pytest.raises(BadRequest, match="目前不能用"):
            await chat.send(c["id"], "嗨")
        updated = await chat.update(c["id"], model="anthropic/claude-haiku-5-5")
        assert updated["model"] == "anthropic/claude-haiku-5-5"
        run = await chat.send(c["id"], "嗨")
        assert run["mode"] is None and run["model"] == "claude-haiku-5-5"
        await wait_done(chat, run["run_id"])
        assert (await chat.update(c["id"], mode="fast"))["model"] is None  # 選模式＝取消指定模型
        with pytest.raises(BadRequest):
            await chat.create("turbo")
        assert c["id"] in [x["id"] for x in await chat.list()]  # 共用資料庫裡可能有時間更晚的真實對話，不比順序
        await chat.delete(c["id"])
        assert c["id"] not in [x["id"] for x in await chat.list()]

    with_db(test)


@needs_db
def test_http_api_and_sse_replay():
    async def test(maker):
        from fastapi import FastAPI

        chat, _ = service(maker, ScriptedAdapter([reply(TextBlock(text="收到"), stop="end_turn")]))
        app = FastAPI()

        async def menu():
            return {"modes": []}

        mount(app, chat, menu)
        async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://127.0.0.1:8100") as h:
            assert (await h.get("/api/conversations", headers={"origin": "https://evil.example"})).status_code == 403
            c = (await h.post("/api/conversations", json={"mode": "fast"})).json()
            r = await h.post(f"/api/conversations/{c['id']}/messages", json={"text": "嗨"})
            assert r.status_code == 202
            run_id = r.json()["run_id"]
            await wait_done(chat, run_id)
            body = (await h.get(f"/api/runs/{run_id}/events", headers={"last-event-id": "1"})).text
            events = [line.removeprefix("event: ") for line in body.splitlines() if line.startswith("event: ")]
            assert events[0] != "run_start" and events[-2:] == ["run_done", "end"]  # 從第 2 個事件開始重播
            assert (await h.get("/api/runs/nope/events")).status_code == 404
            assert (await h.post(f"/api/conversations/{c['id']}/messages", json={"text": " "})).status_code == 400
            assert (await h.get("/api/conversations/nope")).status_code == 404

    with_db(test)


@needs_db
def test_stop_while_tools_run_keeps_finished_results():
    async def test(maker):
        adapter = ScriptedAdapter([reply(call("get_thread", {"thread_id": MID}, 0), call("get_thread", {"thread_id": MID}, 1))])
        chat, calls = service(maker, adapter)
        gate_open = asyncio.Event()
        original = chat.deps.tools

        @asynccontextmanager
        async def slow_tools():
            async with original() as (gate, caller):
                async def slow(name, args):
                    if calls:  # 第二個工具卡住
                        await gate_open.wait()
                    return await caller(name, args)

                yield gate, slow

        chat.deps.tools = slow_tools
        c = await chat.create("fast")
        run = await chat.send(c["id"], "讀兩封")
        while not any(e.type == "tool_result" for e in chat.hub.get(run["run_id"]).events):
            await asyncio.sleep(0.01)
        chat.stop(run["run_id"])
        await wait_done(chat, run["run_id"])
        results = (await chat.get(c["id"]))["messages"][-1]["blocks"]
        assert [b["type"] for b in results] == ["tool_result", "tool_result"]
        assert not results[0]["is_error"] and results[1]["text"] == INTERRUPTED_RESULT

    with_db(test)
