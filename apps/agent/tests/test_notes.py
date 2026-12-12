"""P5-6：工作筆記（決策 #64–#68）。"""

import asyncio

import pytest
from sqlalchemy import select

from agent.core.context import CompactEdit, ContextBudget, ContextGauge
from agent.core.gate import Gate, InvalidArguments
from agent.core.loop import ContextEdited, run_agent
from agent.core.notes import NOTE_RULES, NOTE_SPECS, NOTE_TOOLS, Note, Notebook
from agent.db.tables import WorkNote
from agent.modules.mail.tools import RULES, TRIAGE_TOOLS
from agent.providers.messages import Message, TextBlock, Usage
from tests.test_chat import service, wait_done, with_db
from tests.test_context import RecordingAdapter, SummaryAdapter, thinking
from tests.test_gate import MID, endpoint_specs
from tests.test_loop import HAIKU, NOW, PassMeter, call, reply
from tests.test_triage import needs_db


def book(saved=None):
    async def save(written, removed):
        saved.append(([n.key for n in written], removed))

    return Notebook(save=save if saved is not None else None, now=lambda: NOW)


def test_save_overwrites_by_key_and_empty_note_deletes():
    saved = []
    nb = book(saved)
    asyncio.run(nb.save({"items": [{"key": "a", "note": "第一封"}, {"key": "b", "note": "第二封"}]}))
    asyncio.run(nb.save({"items": [{"key": "a", "note": "改過"}, {"key": "b", "note": ""}]}))
    assert nb.render() == "- a：改過"
    assert saved == [(["a", "b"], []), (["a"], ["b"])]


@pytest.mark.parametrize("args", [
    {"items": []},
    {"items": [{"key": "", "note": "x"}]},
    {"items": [{"key": "a", "note": "字" * 301}]},
])
def test_invalid_items_rejected(args):
    with pytest.raises(InvalidArguments):
        asyncio.run(book().save(args))


def test_total_size_is_capped_and_nothing_is_written():
    saved = []
    nb = book(saved)
    items = [{"key": f"k{i}", "note": "字" * 290} for i in range(50)]
    asyncio.run(nb.save({"items": items}))
    asyncio.run(nb.save({"items": [{"key": f"m{i}", "note": "字" * 290} for i in range(50)]}))
    with pytest.raises(InvalidArguments, match="30,000"):
        asyncio.run(nb.save({"items": [{"key": f"n{i}", "note": "字" * 290} for i in range(50)]}))
    assert len(nb.notes) == 100 and len(saved) == 2


def test_for_summary_lists_only_keys():
    nb = Notebook([Note(f"19ab{i:04x}", "重點" * 100, NOW) for i in range(30)])
    keys = nb.for_summary()
    assert "<work_notes>" in keys and "read_notes" in keys and "共 30 筆" in keys
    assert "19ab001d" in keys and "重點" not in keys
    assert Notebook().for_summary() == ""


def run_with_notes(adapter, nb, messages, caller):
    async def record(_):
        pass

    gate = Gate(RULES, endpoint_specs(), record=record).with_local(NOTE_RULES, NOTE_SPECS)
    allowed = TRIAGE_TOOLS | NOTE_TOOLS
    fixed = ContextGauge("系統", gate.tools_for(allowed)).estimate([])

    async def go():
        return [e async for e in run_agent(
            meter=PassMeter(), adapter=adapter, choice=HAIKU, purpose="chat", system="系統",
            messages=messages, gate=gate, allowed=allowed, caller=nb.wrap(caller),
            budget=ContextBudget(input_limit=fixed + 12_000, max_tokens=1_000), notebook=nb, run_id="r1",
            now=lambda: NOW)]

    return asyncio.run(go())


async def mail(name, args):
    return "信" * 3_000


def test_compaction_keeps_note_keys_written_during_the_run():
    """模型邊讀邊記筆記；有筆記也是壓縮優先（決策 #73），摘要後面附筆記的 key，內容不附。"""
    steps = [reply(thinking(), call("get_email", {"message_id": MID}, 0), usage=Usage()),
             reply(call("save_notes", {"items": [{"key": MID, "note": "報價 1,286,400 元。"}]}, 1), usage=Usage())]
    steps += [reply(thinking(), call("get_email", {"message_id": MID}, i), usage=Usage()) for i in range(2, 6)]
    adapter = SummaryAdapter([*steps, reply(TextBlock(text="整理好了"), stop="end_turn", usage=Usage())],
                             summary="## 已完成\n讀了幾封信")
    nb = Notebook(now=lambda: NOW)

    events = run_with_notes(adapter, nb, [Message.user("整理信")], mail)
    edits = [e.edit for e in events if isinstance(e, ContextEdited)]
    assert events[-1].stop == "done" and edits
    assert all(isinstance(e, CompactEdit) for e in edits) and adapter.summaries >= 1
    assert MID in edits[0].summary and "1,286,400" not in edits[0].summary
    assert nb.notes[MID].text == "報價 1,286,400 元。"


def test_compaction_of_long_history_lists_note_keys():
    """長的是對話本身（沒有工具結果）也一樣壓縮，摘要後面附筆記的 key，不附內容。"""
    nb = Notebook([Note(MID, "報價 1,286,400 元。", NOW)], now=lambda: NOW)
    history = [Message.user("字" * 9_000), Message(role="assistant", content=[TextBlock(text="好的")]), Message.user("整理信")]
    adapter = SummaryAdapter([reply(TextBlock(text="整理好了"), stop="end_turn", usage=Usage())],
                             summary="## 已完成\n讀了幾封信")

    events = run_with_notes(adapter, nb, history, mail)
    compacts = [e.edit for e in events if isinstance(e, ContextEdited) and isinstance(e.edit, CompactEdit)]
    assert events[-1].stop == "done" and compacts and adapter.summaries == 1
    assert "<work_notes>" in compacts[0].summary and MID in compacts[0].summary
    assert "1,286,400" not in compacts[0].summary


@needs_db
def test_chat_keeps_notes_across_turns_and_shows_them_in_the_viewer():
    async def test(maker):
        adapter = RecordingAdapter([
            reply(call("save_notes", {"items": [{"key": MID, "note": "報價 1,286,400 元"}]})),
            reply(TextBlock(text="記好了"), stop="end_turn"),
        ])
        chat, calls = service(maker, adapter)
        c = await chat.create("fast")
        first = await chat.send(c["id"], "記一下")
        await wait_done(chat, first["run_id"])
        assert calls == []  # 筆記在本地處理，不經 MCP
        assert "save_notes" in adapter.seen[0][1]

        # 下一輪（新的執行）讀得到上一輪的筆記
        adapter.responses = [reply(call("read_notes", {}, 1)), reply(TextBlock(text="好"), stop="end_turn")]
        second = await chat.send(c["id"], "剛剛記了什麼")
        await wait_done(chat, second["run_id"])
        result = adapter.sent[-1][-1].content[0]
        assert "報價 1,286,400 元" in result.content[0].text

        ctx = await chat.context(c["id"])
        assert [(n["key"], n["note"]) for n in ctx["notes"]] == [(MID, "報價 1,286,400 元")]

        await chat.delete(c["id"])
        async with maker() as s:
            assert (await s.scalars(select(WorkNote))).all() == []

    with_db(test)
