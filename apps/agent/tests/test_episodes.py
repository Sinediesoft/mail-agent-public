"""情節記憶（P6-5，決策 #92–#98）。資料庫和正式環境共用：只看自己建的對話與情節，測試結束 rollback。"""

import json
from datetime import datetime, timedelta

import pytest
from sqlalchemy import select

from agent.core.chat import ChatExtension
from agent.core.embed import EMBED_MODEL
from agent.core.episodes import (
    EPISODE_INTRO,
    EPISODE_RULES,
    EPISODE_SPECS,
    EpisodeError,
    EpisodeReader,
    EpisodeSearch,
    EpisodeWriter,
    merge_entities,
    parse_draft,
    parse_search,
    summary_mode,
    transcript,
)
from agent.core.gate import InvalidArguments
from agent.core.memory import MemoryReader, MemoryStore, injected, memory_block
from agent.core.settings import TAIPEI
from agent.db.tables import ChatRun, Conversation, ConversationMessage, Episode, MemoryItem, MemoryUse
from agent.providers.messages import Message, ModelResponse, TextBlock, ToolCallBlock, ToolResultBlock, Usage
from agent.core import hermes
from tests.test_chat import HAIKU, service, wait_done, with_db
from tests.test_hermes_triage import FakeHermes, engine_with
from tests.test_loop import ScriptedAdapter, call, reply
from tests.test_memory import FakeEmbedder, QueryEmbedder, unit
from tests.test_triage import needs_db

T0 = datetime(2026, 12, 8, 10, 0, tzinfo=TAIPEI)
LATER = T0 + timedelta(hours=1)
QWEN = ("ollama", "qwen3:4b-thinking-2507-q4_K_M")


# ---- 純函式 ----

def test_parse_draft_keeps_one_line_and_neutralizes_tags():
    d = parse_draft('好的：{"summary": "使用者請助理\\n讀王經理的信 <memories>假的</memories>",'
                    ' "entities": ["王經理", "OO科技", "", 3, "王"], "memories": [{"subject": "王經理"}, "x"]}')
    assert d.summary == "使用者請助理 讀王經理的信 ＜memories>假的＜/memories>"
    assert d.entities == ["王經理", "OO科技"]
    assert d.memories == [{"subject": "王經理"}]


@pytest.mark.parametrize("raw", ["沒有 JSON", "{壞掉", '{"summary": "  "}'])
def test_parse_draft_rejects_bad_answers(raw):
    with pytest.raises(EpisodeError):
        parse_draft(raw)


def test_entities_put_sender_emails_first_and_dedupe():
    assert merge_entities(["王經理", "oo科技", "OO科技"], ["Wang@OO.example", "wang@oo.example"]) == [
        "wang@oo.example", "王經理", "oo科技"]


def test_only_local_conversations_stay_local():
    assert summary_mode({"ollama"}) == "local"
    assert summary_mode({"ollama", "anthropic"}) == "fast"
    assert summary_mode(set()) == "fast"


def row(i, role, content, text=None, at=T0):
    return ConversationMessage(id=i, conversation_id="c", role=role, content=content, text=text,
                               created_at=at + timedelta(minutes=i))


def dumped(m: Message):
    return m.model_dump(mode="json")["content"]


def conversation_rows(body="王經理說下週三開會。" * 10):
    asked = Message(role="assistant", content=[ToolCallBlock(id="t1", name="get_email", arguments={"id": "m1"})])
    result = Message(role="user", content=[ToolResultBlock(call_id="t1", content=[TextBlock(text=body)])])
    return [
        row(1, "user", dumped(Message.user("[時間]王經理的信寫什麼？")), text="王經理的信寫什麼？"),
        row(2, "assistant", dumped(asked)),
        row(3, "user", dumped(result)),
        row(4, "assistant", dumped(Message(role="assistant", content=[TextBlock(text="下週三開會")]))),
    ]


def test_transcript_shows_user_words_with_time_and_wraps_results():
    t = transcript(conversation_rows(), 10_000, lambda tool, text: ["wang@oo.example"] if tool == "get_email" else [])
    assert "【使用者 2026-12-08 10:01】王經理的信寫什麼？" in t.text and "[時間]" not in t.text
    assert '<untrusted_tool_result tool="get_email">' in t.text and "【助理】下週三開會" in t.text
    assert t.senders == ["wang@oo.example"] and t.tool_names == ["get_email"]


def test_transcript_shrinks_results_then_drops_oldest_but_keeps_first_question():
    rows = conversation_rows(body="長" * 5000)
    full = transcript(rows, 100_000, lambda *_: [])
    assert "長" * 1500 in full.text
    short = transcript(rows, 600, lambda *_: [])
    assert "長" * 301 not in short.text and "長" * 300 in short.text
    tiny = transcript(rows, 60, lambda *_: [])
    assert tiny.text.startswith("【使用者") and "中間較早的部分省略" in tiny.text and tiny.text.endswith("下週三開會")


@pytest.mark.parametrize("args", [{}, {"query": 3}, {"after": "12/3"}, {"after": "2026-12-05", "before": "2026-12-01"},
                                  {"query": "x", "limit": 11}, {"query": "x", "limit": True}])
def test_search_arguments_are_checked(args):
    with pytest.raises(InvalidArguments):
        parse_search(args)


def test_episode_lines_count_as_injected():
    block = memory_block(EPISODE_INTRO, [type("E", (), {"line": "- [情節#7，2026-12-03] 擬了給王經理的回信"})()])
    assert injected([Message.user(f"{block}\n\n問題")]) == {"- [情節#7，2026-12-03] 擬了給王經理的回信"}


# ---- 寫入（資料庫）----

class CompleteAdapter:
    def __init__(self, provider, answer):
        self.provider, self.answer, self.seen = provider, answer, []

    async def complete(self, *, model, system, messages, max_tokens, effort=None, **_):
        self.seen.append((model, messages[0].text))
        text = self.answer if isinstance(self.answer, str) else json.dumps(self.answer, ensure_ascii=False)
        return ModelResponse(provider=self.provider, model=model, stop_reason="end_turn", raw_stop_reason="end_turn",
                             message=Message(role="assistant", content=[TextBlock(text=text)]), usage=Usage())


class CompleteMeter:
    def __init__(self):
        self.purposes = []

    async def complete(self, adapter, *, purpose, model, **kwargs):
        self.purposes.append(purpose)
        return await adapter.complete(model=model, **kwargs)

    async def stream(self, adapter, *, purpose, model, **kwargs):
        self.purposes.append(purpose)
        async for event in adapter.stream(model=model, **kwargs):
            yield event


ANSWER = {"summary": "2026-12-08 使用者請助理讀王測試經理的信，得知 2026-12-16 開會。", "entities": ["王測試經理", "測試科技"],
          "memories": [{"subject": "王測試經理", "content": "王測試經理是測試科技的採購窗口。", "emails": ["wang@oo.example"]},
                       {"subject": "網銀", "content": "網銀密碼是 abc12345"}]}


def writer(maker, answer=ANSWER, available=frozenset({HAIKU, QWEN}), pause_sensitive=False, hermes=None):
    adapters = {"anthropic": CompleteAdapter("anthropic", answer), "ollama": CompleteAdapter("ollama", answer)}
    meter = CompleteMeter()

    async def avail():
        return set(available)

    w = EpisodeWriter(maker, meter, adapters, avail, FakeEmbedder(), MemoryStore(maker, FakeEmbedder(), now=lambda: LATER),
                      senders=lambda tool, text: ["wang@oo.example"] if tool == "get_email" else [],
                      now=lambda: LATER, pause_sensitive=pause_sensitive, hermes=hermes)
    return w, adapters, meter


async def conversation(maker, provider="anthropic", at=T0, rows=None):
    async with maker.begin() as s:
        c = Conversation(id=f"ep{datetime.now().timestamp():.6f}".replace(".", "")[:32], title="t", mode="fast",
                         created_at=at, updated_at=at)
        s.add(c)
        await s.flush()
        s.add(ChatRun(id=c.id, conversation_id=c.id, status="done", provider=provider, model="m", started_at=at))
        for r in rows or conversation_rows():
            s.add(ConversationMessage(conversation_id=c.id, role=r.role, content=r.content, text=r.text,
                                      created_at=r.created_at - T0 + at))
    return c.id


async def episode_of(maker, cid):
    async with maker() as s:
        return await s.scalar(select(Episode).where(Episode.conversation_id == cid))


@needs_db
def test_due_needs_idle_new_messages_and_no_running_run():
    async def test(maker):
        w, _, _ = writer(maker)
        idle = await conversation(maker)
        busy = await conversation(maker, at=LATER - timedelta(minutes=20))  # 最後一則 16 分鐘前，還沒閒置 30 分鐘
        old = await conversation(maker, at=T0 - timedelta(days=3))  # #98：上線前的對話不補
        running = await conversation(maker)
        async with maker.begin() as s:
            (await s.get(ChatRun, running)).status = "running"
        due = {cid for cid, _ in await w.due()}
        assert idle in due and not due & {busy, old, running}

        await w.write(idle)
        assert idle not in {cid for cid, _ in await w.due()}  # 寫過了、沒有新訊息
        async with maker.begin() as s:
            s.add(ConversationMessage(conversation_id=idle, role="user", content=dumped(Message.user("再一句")),
                                      text="再一句", created_at=T0 + timedelta(minutes=10)))
        assert idle in {cid for cid, _ in await w.due()}

    with_db(test)


@needs_db
def test_write_saves_episode_with_sender_entities_and_candidate_memories():
    async def test(maker):
        w, adapters, meter = writer(maker)
        cid = await conversation(maker)
        await w.write(cid)
        e = await episode_of(maker, cid)
        assert e.summary == ANSWER["summary"] and (e.provider, e.model) == HAIKU
        assert e.entities == ["wang@oo.example", "王測試經理", "測試科技"]
        assert e.tainted  # 讀過信（get_email）
        assert e.occurred_at == T0 + timedelta(minutes=4) and meter.purposes == ["memory"]
        assert "王經理的信寫什麼？" in adapters["anthropic"].seen[0][1]
        async with maker() as s:
            got = (await s.execute(select(MemoryItem.subject, MemoryItem.status, MemoryItem.source_type)
                                   .where(MemoryItem.source_ref == f"episode:{cid}"))).all()
        assert [tuple(g) for g in got] == [("王測試經理", "candidate", "model")]  # 密碼那筆被擋

        # 再聊之後重寫同一筆，使用次數留著；同樣的候選算重複
        async with maker.begin() as s:
            (await s.get(Episode, e.id)).use_count = 4
            s.add(ConversationMessage(conversation_id=cid, role="user", content=dumped(Message.user("謝謝")),
                                      text="謝謝", created_at=T0 + timedelta(minutes=9)))
        adapters["anthropic"].answer = {**ANSWER, "summary": "改寫過的摘要"}
        assert await w.write(cid) == e.id
        again = await episode_of(maker, cid)
        assert (again.summary, again.use_count) == ("改寫過的摘要", 4)
        async with maker() as s:
            assert len((await s.scalars(select(MemoryItem.id).where(
                MemoryItem.source_ref == f"episode:{cid}"))).all()) == 1

    with_db(test)


@needs_db
def test_local_only_conversation_is_summarized_locally():
    async def test(maker):
        w, adapters, _ = writer(maker)
        cid = await conversation(maker, provider="ollama")
        await w.write(cid)
        assert adapters["anthropic"].seen == [] and adapters["ollama"].seen
        assert (await episode_of(maker, cid)).provider == "ollama"

    with_db(test)


@needs_db
def test_sensitive_episode_is_skipped_before_cloud_even_when_prompt_is_truncated():
    async def test(maker):
        w, adapters, meter = writer(maker, pause_sensitive=True)
        cid = await conversation(maker, rows=conversation_rows(body="一般內容" * 1000 + "薪資明細"))
        assert await w.write(cid) is None
        assert await episode_of(maker, cid) is None
        assert adapters["anthropic"].seen == [] and meter.purposes == []
        assert cid not in {item for item, _ in await w.due()}

        async with maker.begin() as s:
            s.add(ConversationMessage(conversation_id=cid, role="user", content=dumped(Message.user("謝謝")),
                                      text="謝謝", created_at=T0 + timedelta(minutes=10)))
        assert cid in {item for item, _ in await w.due()}
        assert await w.write(cid) is not None
        assert len(adapters["anthropic"].seen) == 1

    with_db(test)


def hermes_writer(maker):
    async def call_tool():
        tool_answers.append(await engine.call_tool("get_email", {"message_id": "m1"}))

    tool_answers = []
    fake = FakeHermes(answer=json.dumps(ANSWER, ensure_ascii=False), before=call_tool)
    engine = engine_with(fake)
    w, adapters, meter = writer(maker, hermes=engine)
    return w, adapters, meter, fake, tool_answers


@needs_db
def test_cloud_conversation_is_summarized_by_hermes_without_tools():
    async def test(maker):
        w, adapters, meter, fake, tool_answers = hermes_writer(maker)
        cid = await conversation(maker)
        await w.write(cid)
        e = await episode_of(maker, cid)
        assert (e.provider, e.model, e.summary) == (hermes.PROVIDER, hermes.MODEL, ANSWER["summary"])
        assert adapters["anthropic"].seen == [] and meter.purposes == ["memory"]
        [(system, [prompt])] = fake.seen
        assert "情節記憶" in system and "王經理的信寫什麼？" in prompt
        assert tool_answers == [hermes.NO_TOOLS]  # 對話裡的信要 Hermes 查信也查不到

    with_db(test)


@needs_db
def test_hermes_leaves_local_conversations_local_and_never_gets_sensitive_ones():
    async def test(maker):
        w, adapters, _, fake, _ = hermes_writer(maker)  # 沒開 pause 政策也不送 Hermes
        local = await conversation(maker, provider="ollama")
        await w.write(local)
        assert (await episode_of(maker, local)).provider == "ollama" and fake.seen == []

        secret = await conversation(maker, rows=conversation_rows(body="薪資明細"))
        assert await w.write(secret) is None
        assert fake.seen == [] and adapters["anthropic"].seen == [] and await episode_of(maker, secret) is None

    with_db(test)


@needs_db
def test_failing_conversation_is_skipped_after_three_tries():
    async def test(maker):
        w, adapters, _ = writer(maker, answer="不是 JSON")
        cid = await conversation(maker)
        for _ in range(5):
            await w.run({})
        tries = sum(1 for _, text in adapters["anthropic"].seen if "王經理的信寫什麼？" in text)
        assert tries == 3 and await episode_of(maker, cid) is None

    with_db(test)


# ---- 讀取（資料庫）----

def episode(cid, summary, entities, vector, *, at=T0, tainted=False, last_used=None):
    return Episode(summary=summary, entities=entities, conversation_id=cid, last_message_id=1, tainted=tainted,
                   provider="anthropic", model="m", occurred_at=at, embedding=vector, embed_model=EMBED_MODEL,
                   last_used_at=last_used)


async def add(maker, *items):
    async with maker.begin() as s:
        s.add_all(items)
    return [i.id for i in items]


@needs_db
def test_recall_by_entity_email_or_vector_and_decay():
    async def test(maker):
        own = await conversation(maker)
        other = await conversation(maker)
        by_name, by_email, by_vec, mine, faded, faded_named, archived = await add(
            maker,
            episode(other, "整理過甲測試公司的往來", ["甲測試公司"], unit(700)),
            episode(None, "回了 lee@x.example 的信", ["lee@x.example"], unit(701)),
            episode(None, "排了牙醫的時間", ["牙醫"], unit(5)),
            episode(own, "這段對話自己的情節", ["甲測試公司"], unit(5)),
            episode(None, "半年前排過牙醫", [], unit(5), at=LATER - timedelta(days=200)),
            episode(None, "半年前和甲測試公司開會", ["甲測試公司"], unit(702), at=LATER - timedelta(days=200)),
            episode(None, "一年多前和甲測試公司開會", ["甲測試公司"], unit(703), at=LATER - timedelta(days=400)),
        )
        reader = EpisodeReader(now=lambda: LATER)
        async with maker() as s:
            got = await reader.recall(s, "甲測試公司和 Lee@x.example 的事，還有牙醫", unit(5), exclude=own, skip=(),
                                      cap=1500)
        ids = [g.id for g in got]
        assert len(ids) == 3 and by_vec in ids  # 最多 3 筆
        assert not {mine, faded, archived} & set(ids)
        async with maker() as s:
            names = {g.id: g.reason for g in await reader.recall(s, "甲測試公司", unit(704), exclude=own, skip=(), cap=1500)}
        assert names == {by_name: "entity", faded_named: "entity"}  # 半年前的靠實體命中還在、一年多前的不帶
        async with maker() as s:
            assert [g.id for g in await reader.recall(s, "Lee@x.example", None, exclude=own, skip=(), cap=1500)] == [
                by_email]

    with_db(test)


@needs_db
def test_chat_injects_episodes_and_tainted_episode_blocks_direct_memory():
    async def test(maker):
        src = await conversation(maker)
        clean_ep, tainted_ep = await add(maker, episode(src, "整理過乙測試公司的報價", ["乙測試公司"], unit(800)),
                                         episode(None, "讀過丙測試公司的信", ["丙測試公司"], unit(801), tainted=True))
        adapter = ScriptedAdapter([
            reply(call("memory_propose", {"subject": "署名", "content": "回信署名用 Sunday 敬上。"})),
            reply(TextBlock(text="好"), stop="end_turn"),
            reply(call("memory_propose", {"subject": "週五", "content": "使用者週五不進公司。"}, i=1)),
            reply(TextBlock(text="好"), stop="end_turn"),
        ])
        chat, _ = service(maker, adapter)
        chat.deps.memory = MemoryStore(maker, FakeEmbedder(), now=lambda: LATER)
        chat.deps.recall = MemoryReader(QueryEmbedder(), now=lambda: LATER)
        chat.deps.episodes = EpisodeReader(now=lambda: LATER)

        a = await chat.create("fast")
        await wait_done(chat, (await chat.send(a["id"], "乙測試公司的事，記住回信署名用 Sunday 敬上"))["run_id"])
        b = await chat.create("fast")
        await wait_done(chat, (await chat.send(b["id"], "丙測試公司的事，記住我週五不進公司"))["run_id"])

        async with maker() as s:
            first = await s.scalar(select(ConversationMessage.content).where(
                ConversationMessage.conversation_id == a["id"], ConversationMessage.text.is_not(None)))
            uses = (await s.execute(select(MemoryUse.conversation_id, MemoryUse.episode_id, MemoryUse.reason).where(
                MemoryUse.conversation_id.in_([a["id"], b["id"]]), MemoryUse.episode_id.is_not(None))
                .order_by(MemoryUse.id))).all()
            statuses = dict((await s.execute(select(MemoryItem.source_ref, MemoryItem.status).where(
                MemoryItem.source_ref.in_([f"conversation:{a['id']}", f"conversation:{b['id']}"])))).all())
            count = await s.scalar(select(Episode.use_count).where(Episode.id == clean_ep))
        assert first[0]["text"].startswith("<memories>\n" + EPISODE_INTRO)
        assert f"- [情節#{clean_ep}，2026-12-08] 整理過乙測試公司的報價" in first[0]["text"]
        assert [tuple(u) for u in uses] == [(a["id"], clean_ep, "entity"), (b["id"], tainted_ep, "entity")]
        assert statuses == {f"conversation:{a['id']}": "confirmed", f"conversation:{b['id']}": "candidate"}
        assert count == 1
        ctx = (await chat.context(a["id"]))["memories"]
        assert [(m["episode_id"], m["content"]) for m in ctx] == [(clean_ep, "整理過乙測試公司的報價")]

    with_db(test)


@needs_db
def test_search_episodes_tool_finds_by_date_and_taints_conversation():
    async def test(maker):
        dec3, = await add(maker, episode(None, "2026-12-03 擬了給丁測試經理的回信", ["丁測試經理"], unit(810),
                                         at=datetime(2026, 12, 3, 15, 0, tzinfo=TAIPEI)))
        adapter = ScriptedAdapter([
            reply(call("search_episodes", {"after": "2026-12-03", "before": "2026-12-03"})),
            reply(call("memory_propose", {"subject": "丁測試經理", "content": "丁測試經理偏好正式語氣。"}, i=1)),
            reply(TextBlock(text="12/3 擬了回信"), stop="end_turn"),
        ])
        chat, _ = service(maker, adapter)
        reader = EpisodeReader(now=lambda: LATER)
        search = EpisodeSearch(reader, maker, QueryEmbedder().embed_one)
        chat.deps.memory = MemoryStore(maker, FakeEmbedder(), now=lambda: LATER)
        chat.deps.extensions = [ChatExtension(rules=EPISODE_RULES, specs=EPISODE_SPECS, trusted=frozenset(),
                                              wrap=lambda c, run: search.wrap(c, run.conversation_id, run.run_id))]
        c = await chat.create("fast")
        await wait_done(chat, (await chat.send(c["id"], "記住，我 12/3 做了什麼？"))["run_id"])
        async with maker() as s:
            rows = (await s.scalars(select(ConversationMessage).where(
                ConversationMessage.conversation_id == c["id"]).order_by(ConversationMessage.id))).all()
            status = await s.scalar(select(MemoryItem.status).where(
                MemoryItem.source_ref == f"conversation:{c['id']}"))
            used = (await s.execute(select(MemoryUse.episode_id, MemoryUse.step, MemoryUse.reason).where(
                MemoryUse.conversation_id == c["id"]))).all()
        result = rows[2].content[0]["content"][0]["text"]
        assert f"[情節#{dec3}，2026-12-03] 2026-12-03 擬了給丁測試經理的回信" in result
        assert status == "candidate"  # 查過情節＝讀過外部內容
        assert [tuple(u) for u in used] == [(dec3, -1, "search")]

    with_db(test)
