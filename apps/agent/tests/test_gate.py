"""P3-2：權限閘（用途白名單、等級、參數檢查、紀錄）與郵件模組的工具登記。"""

import asyncio
import json
import os

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker

from agent.core.audit import db_recorder
from agent.core.gate import Gate, Level, ToolRule, spec_from_mcp
from agent.db.engine import make_engine
from agent.db.tables import ToolCall
from agent.modules.mail.tools import CHAT_TOOLS, RULES, TRIAGE_TOOLS
from agent.providers.messages import ToolCallBlock

MID = "1a243c7a33a479d8"


def endpoint_specs():
    """模擬 n8n list_tools 回傳的 schema（含 $schema、labels 沒有型別），外加一個沒登記的工具。"""
    def spec(name, props):
        return spec_from_mcp(name, f"{name} 說明", {
            "$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object",
            "properties": props, "required": list(props), "additionalProperties": True})
    s = {"type": "string"}
    return [
        spec("search_emails", {"query": s, "max_results": {"type": "number"}}),
        spec("get_email", {"message_id": s}),
        spec("get_thread", {"thread_id": s}),
        spec("add_labels", {"message_id": s, "labels": {"description": "標籤名稱陣列"}}),
        spec("archive", {"message_id": s}),
        spec("create_draft", {"reply_to_message_id": s, "to": s, "subject": s, "body": s}),
        spec("calendar_freebusy", {"time_min": s, "time_max": s}),
        spec("list_events", {"time_min": s, "time_max": s}),
        spec("create_reminder", {"title": s, "description": s, "start": s, "end": s}),
        spec("delete_everything", {}),
    ]


class Harness:
    def __init__(self, rules=RULES, **gate_kwargs):
        self.records = []
        self.calls = []

        async def record(r):
            self.records.append(r)

        self.gate = Gate(rules, endpoint_specs(), record=record, **gate_kwargs)

    async def caller(self, name, args):
        self.calls.append((name, args))
        if args.get("message_id") == "ffffffffffffffff":
            raise RuntimeError("NodeOperationError: The resource you are requesting could not be found")
        return json.dumps([{"id": args.get("message_id", ""), "labelIds": ["INBOX"]}])

    def run(self, name, args, allowed=CHAT_TOOLS):
        call = ToolCallBlock(id="c1", name=name, arguments=args)
        return asyncio.run(self.gate.run(call, allowed=allowed, caller=self.caller, purpose="triage", run_id="r1"))


def test_tools_for_filters_by_registration_and_purpose():
    h = Harness()
    assert h.gate.unregistered == ["delete_everything"]
    assert {t.name for t in h.gate.tools_for(TRIAGE_TOOLS)} == TRIAGE_TOOLS
    assert "delete_everything" not in {t.name for t in h.gate.tools_for(CHAT_TOOLS | {"delete_everything"})}
    labels = next(t for t in h.gate.tools_for(TRIAGE_TOOLS) if t.name == "add_labels")
    assert labels.parameters["properties"]["labels"]["type"] == "array"
    assert labels.parameters["properties"]["labels"]["description"] == "標籤名稱陣列"
    assert "$schema" not in labels.parameters


def test_triage_cannot_archive_even_if_model_asks():
    h = Harness()
    result = h.run("archive", {"message_id": MID}, allowed=TRIAGE_TOOLS)
    assert result.is_error and "不能使用工具 archive" in result.content[0].text
    assert h.calls == []
    assert h.records[0].status == "denied" and h.records[0].level is Level.REVERSIBLE


def test_unregistered_tool_denied():
    h = Harness()
    assert h.run("delete_everything", {}, allowed={"delete_everything"}).is_error
    assert h.calls == [] and h.records[0].level is None


def test_read_and_reversible_execute_and_are_formatted():
    h = Harness()
    result = h.run("add_labels", {"message_id": MID, "labels": ["AI/待辦"]}, allowed=TRIAGE_TOOLS)
    assert not result.is_error
    assert result.content[0].text.startswith(f"已更新信件 {MID} 的標籤")
    assert h.calls == [("add_labels", {"message_id": MID, "labels": ["AI/待辦"]})]
    r = h.records[0]
    assert (r.status, r.run_id, r.purpose, r.level) == ("ok", "r1", "triage", Level.REVERSIBLE)
    assert r.result_chars > 0


@pytest.mark.parametrize("name,args,needle", [
    ("add_labels", {"message_id": MID, "labels": ["待辦"]}, "AI/ 開頭"),
    ("add_labels", {"message_id": MID, "labels": ["AI/a/b"]}, "一層"),
    ("add_labels", {"message_id": "../../settings", "labels": ["AI/x"]}, "Gmail 的 ID"),
    ("search_emails", {"query": "is:unread", "max_results": 50}, "1～20"),
    ("search_emails", {"query": "is:unread", "max_results": 20, "page_token": 3}, "page_token"),
    ("create_draft", {"reply_to_message_id": MID, "to": "x@evil.com", "subject": "", "body": "hi"}, "沿用原信"),
    ("create_draft", {"reply_to_message_id": "", "to": "不是信箱", "subject": "s", "body": "hi"}, "收件人格式"),
    ("create_reminder", {"title": "t", "description": "", "start": "2026-12-06T10:00:00+08:00",
                         "end": "2026-12-08T10:00:00+08:00"}, "時間範圍"),
    ("list_events", {"time_min": "2026-12-06", "time_max": "2026-12-07T00:00:00+08:00"}, "時區"),
])
def test_invalid_arguments_rejected_before_calling(name, args, needle):
    h = Harness()
    result = h.run(name, args)
    assert result.is_error and needle in result.content[0].text
    assert h.calls == [] and h.records[0].status == "invalid"


def test_valid_new_draft_and_reminder_pass():
    h = Harness()
    assert not h.run("create_draft", {"reply_to_message_id": "", "to": "王 <a@example.com>", "subject": "s", "body": "b"}).is_error
    assert not h.run("create_reminder", {"title": "t", "description": "", "start": "2026-12-06T10:00:00+08:00",
                                         "end": "2026-12-06T10:15:00+08:00"}).is_error


def test_endpoint_error_returned_to_model():
    h = Harness()
    result = h.run("get_email", {"message_id": "ffffffffffffffff"})
    assert result.is_error and "工具執行失敗" in result.content[0].text
    assert "<untrusted_tool_result" in result.content[0].text
    assert h.records[0].status == "error" and "could not be found" in h.records[0].error


def test_reversible_ask_mode_and_approval_level_not_executed():
    h = Harness(reversible_mode="ask")
    assert "需要你本人核准" in h.run("archive", {"message_id": MID}).content[0].text
    assert h.run("get_email", {"message_id": MID}).is_error is False  # 讀取不受影響
    rules = [ToolRule("archive", Level.APPROVAL)]
    h2 = Harness(rules=rules)
    assert h2.run("archive", {"message_id": MID}, allowed={"archive"}).is_error
    assert h2.calls == [] and h2.records[0].status == "needs_approval"


def test_unformatted_tool_wrapped_as_untrusted():
    h = Harness(rules=[ToolRule("get_email", Level.READ)])
    text = h.run("get_email", {"message_id": MID}, allowed={"get_email"}).content[0].text
    assert text.startswith('<untrusted_tool_result tool="get_email">')


@pytest.mark.skipif("AGENT_DB_PASSWORD" not in os.environ, reason="用 獨立測試資料庫才可執行")
def test_db_recorder_writes_tool_calls():
    async def run():
        engine = make_engine()
        async with engine.connect() as conn:
            outer = await conn.begin()
            maker = async_sessionmaker(bind=conn, join_transaction_mode="create_savepoint")
            gate = Gate(RULES, endpoint_specs(), record=db_recorder(maker))

            async def caller(name, args):
                return json.dumps([{"id": MID, "labelIds": []}])

            for name, args in [("archive", {"message_id": MID}), ("add_labels", {"message_id": MID, "labels": ["x"]})]:
                await gate.run(ToolCallBlock(id="c", name=name, arguments=args), allowed=TRIAGE_TOOLS | {"archive"},
                               caller=caller, purpose="triage", run_id="test-run")
            async with maker() as session:
                rows = (await session.scalars(select(ToolCall).where(ToolCall.run_id == "test-run").order_by(ToolCall.id))).all()
            await outer.rollback()
        await engine.dispose()
        return rows

    rows = asyncio.run(run())
    assert [(r.tool, r.level, r.status) for r in rows] == [("archive", "reversible", "ok"), ("add_labels", "reversible", "invalid")]
    assert rows[1].arguments == {"message_id": MID, "labels": ["x"]}


def test_raw_result_for_fixed_pipelines():
    """固定流程（自動判讀）拿原始 JSON 自己解析，但白名單、參數檢查、紀錄照舊。"""
    h = Harness()

    def run_raw(name, args):
        call = ToolCallBlock(id="c1", name=name, arguments=args)
        return asyncio.run(h.gate.run(call, allowed=TRIAGE_TOOLS, caller=h.caller, purpose="triage", raw=True))

    ok = run_raw("get_email", {"message_id": MID})
    assert not ok.is_error and json.loads(ok.content[0].text) == [{"id": MID, "labelIds": ["INBOX"]}]
    bad = run_raw("add_labels", {"message_id": MID, "labels": ["重要"]})
    assert bad.is_error and "AI/" in bad.content[0].text
    denied = run_raw("archive", {"message_id": MID})
    assert denied.is_error
    assert [r.status for r in h.records] == ["ok", "invalid", "denied"]
