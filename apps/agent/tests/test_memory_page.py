"""記憶頁（P6-6，決策 #99–#102）。資料庫和正式環境共用：只看自己建的資料，測試結束 rollback。"""

from datetime import timedelta

import httpx2
import pytest
from fastapi import FastAPI
from sqlalchemy import select

from agent.core.api import mount
from agent.core.episodes import EpisodeAdmin, EpisodeReader
from agent.core.memory import Conflict, MemoryStore, Outcome
from agent.db.tables import ClassificationFeedback, ConversationMessage, EmailRecord, MemoryItem
from agent.modules.mail.procedural import Procedures, parse_rule
from agent.providers.messages import Message
from tests.test_chat import NOW, service, with_db
from tests.test_episodes import LATER, T0, add, conversation, dumped, episode, episode_of, writer
from tests.test_loop import ScriptedAdapter
from tests.test_memory import FakeEmbedder, QueryEmbedder, actions, proposal, statuses, unit
from tests.test_procedural import with_db as with_clean_db
from tests.test_triage import needs_db


async def replaces(maker, memory_id):
    async with maker() as s:
        return await s.scalar(select(MemoryItem.replaces_id).where(MemoryItem.id == memory_id))


@needs_db
def test_edit_saves_new_version_and_undo_restores_old():
    async def test(maker):
        store = MemoryStore(maker, FakeEmbedder(), now=lambda: NOW)
        old = (await store.propose(proposal(), direct=True, source_ref="conversation:a", reason="r")).memory_id
        new = await store.edit(old, proposal(content="王經理改成偏好輕鬆語氣。"))
        assert await statuses(maker, old, new) == {old: "archived", new: "confirmed"}
        assert await replaces(maker, new) == old
        assert await actions(maker, new) == ["edit"]
        async with maker() as s:
            assert (await s.get(MemoryItem, new)).source_ref == "conversation:a"  # 來源跟著新版本

        with pytest.raises(Conflict):
            await store.edit(old, proposal(content="封存的不能改。"))
        with pytest.raises(Conflict, match="沒有改"):
            await store.edit(new, proposal(content="王經理改成偏好輕鬆語氣。"))
        other = (await store.propose(proposal("台電", "台電的信歸帳單。"), direct=True, source_ref=None,
                                     reason="r")).memory_id
        with pytest.raises(Conflict, match=f"#{other}"):
            await store.edit(new, proposal("台電", "台電的信都是帳單。"))

        await store.undo(new)
        assert await statuses(maker, old, new) == {old: "confirmed"}

    with_db(test)


@needs_db
def test_editing_candidate_confirms_the_edited_version():
    async def test(maker):
        store = MemoryStore(maker, FakeEmbedder(), now=lambda: NOW)
        old = (await store.propose(proposal(), direct=True, source_ref=None, reason="r")).memory_id
        cand = (await store.propose(proposal(content="王經理偏好輕鬆語氣。", replaces=old), direct=False,
                                    source_ref="episode:x", reason="r")).memory_id
        new = await store.edit(cand, proposal(content="王經理對內輕鬆、對外正式。"))
        assert await statuses(maker, old, cand, new) == {old: "archived", new: "confirmed"}
        assert await replaces(maker, new) == old
        assert await actions(maker, cand) == ["propose", "reject"]

        lone = (await store.propose(proposal("台電", "台電的信歸帳單。"), direct=False, source_ref=None,
                                    reason="r")).memory_id
        fixed = await store.edit(lone, proposal("台電", "台電的信歸帳單，不用回。"))
        assert await statuses(maker, lone, fixed) == {fixed: "confirmed"}
        assert await replaces(maker, fixed) is None

    with_db(test)


@needs_db
def test_muted_memory_stays_off_and_still_blocks_the_same_proposal():
    async def test(maker):
        store = MemoryStore(maker, FakeEmbedder(), now=lambda: NOW)
        mid = (await store.propose(proposal(), direct=True, source_ref=None, reason="r")).memory_id
        await store.mute(mid)
        assert await statuses(maker, mid) == {mid: "muted"}
        assert any(m["id"] == mid and m["status"] == "muted" for m in await store.list())
        again = await store.propose(proposal(content="王經理喜歡正式語氣。"), direct=False, source_ref=None, reason="r")
        assert again == Outcome("duplicate", mid)  # 不要再提：模型提一樣的也不會變成新的候選
        with pytest.raises(Conflict):
            await store.edit(mid, proposal(content="不要再提的要先恢復才能改。"))
        with pytest.raises(Conflict):
            await store.mute(mid)
        await store.unmute(mid)
        assert await statuses(maker, mid) == {mid: "confirmed"}
        assert await actions(maker, mid) == ["create", "mute", "unmute"]

    with_db(test)


@needs_db
def test_delete_removes_memory_with_its_old_versions():
    async def test(maker):
        store = MemoryStore(maker, FakeEmbedder(), now=lambda: NOW)
        v1 = (await store.propose(proposal(), direct=True, source_ref=None, reason="r")).memory_id
        v2 = await store.edit(v1, proposal(content="第二版。"))
        v3 = await store.edit(v2, proposal(content="第三版。"))
        with pytest.raises(Conflict):
            await store.delete(v2)  # 封存的舊版本跟著現行版本刪
        await store.delete(v3)
        assert await statuses(maker, v1, v2, v3) == {}
        assert (await actions(maker, v1))[-1] == "delete"
        assert not {v1, v2, v3} & {m["id"] for m in await store.list()}

    with_db(test)


@needs_db
def test_muted_episode_is_not_recalled_but_still_searchable():
    async def test(maker):
        other = await conversation(maker)
        (eid,) = await add(maker, episode(other, "整理過乙測試公司的往來", ["乙測試公司"], unit(710)))
        admin, reader = EpisodeAdmin(maker), EpisodeReader(now=lambda: LATER)

        async def recalled():
            async with maker() as s:
                return [e.id for e in await reader.recall(s, "乙測試公司", unit(711), exclude="x", skip=(), cap=1500)]

        assert await recalled() == [eid]
        assert await admin.set_muted(eid, True)
        assert await recalled() == []
        async with maker() as s:
            found = await reader.search(s, unit(710), exclude="x", after=None, before=None, limit=10)
        assert eid in [e.id for e in found]
        assert next(e for e in await admin.list() if e["id"] == eid)["muted"] is True
        assert await admin.set_muted(eid, False)
        assert await recalled() == [eid]
        assert not await admin.set_muted(999_999_999, True)

    with_db(test)


@needs_db
def test_deleted_episode_is_only_rewritten_from_newer_messages():
    async def test(maker):
        w, adapters, _ = writer(maker)
        cid = await conversation(maker)
        await w.write(cid)
        admin = EpisodeAdmin(maker)
        assert await admin.delete((await episode_of(maker, cid)).id)
        assert await episode_of(maker, cid) is None
        assert cid not in {c for c, _ in await w.due()}  # 刪掉的不會被排程寫回來

        async with maker.begin() as s:
            s.add(ConversationMessage(conversation_id=cid, role="user", content=dumped(Message.user("[時間]改約週四")),
                                      text="改約週四", created_at=T0 + timedelta(minutes=10)))
        assert cid in {c for c, _ in await w.due()}
        await w.write(cid)
        seen = adapters["anthropic"].seen[-1][1]
        assert "改約週四" in seen and "王經理的信寫什麼" not in seen
        assert not await admin.delete(999_999_999)

    with_db(test)


@needs_db
def test_feedback_list_shows_subject_and_delete():
    mid = "ab12cd34ef560301"

    async def test(maker):
        procedures = Procedures(maker, QueryEmbedder())
        async with maker.begin() as s:
            s.add(EmailRecord(message_id=mid, sender="x <bill@x.example>", subject="12 月帳單"))
            await s.flush()
            fb = ClassificationFeedback(message_id=mid, sender="bill@x.example", from_category="通知",
                                        to_category="帳單", source="gmail", status="confirmed")
            s.add(fb)
        items = await procedures.list_feedback()
        assert [(i["id"], i["subject"], i["to_category"]) for i in items] == [(fb.id, "12 月帳單", "帳單")]
        assert await procedures.delete_feedback(fb.id)
        assert not await procedures.delete_feedback(fb.id)
        assert await procedures.list_feedback() == []

    with_clean_db(test)


@needs_db
def test_memory_page_http():
    async def test(maker):
        chat, _ = service(maker, ScriptedAdapter([]))
        store = MemoryStore(maker, FakeEmbedder(), now=lambda: NOW)
        rule = (await store.propose(parse_rule({"sender": "bill@p66.example", "category": "帳單"}), direct=True,
                                    source_ref=None, reason="r")).memory_id
        cid = await conversation(maker)
        (eid,) = await add(maker, episode(cid, "測試情節", [], unit(720)))
        app = FastAPI()

        async def menu():
            return {"modes": []}

        mount(app, chat, menu, memory=store, rules=parse_rule, episodes=EpisodeAdmin(maker))
        async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://127.0.0.1:8100") as h:
            assert (await h.get("/api/memories", headers={"origin": "https://evil.example"})).status_code == 403
            listed = {m["id"]: m for m in (await h.get("/api/memories")).json()["items"]}
            assert listed[rule]["layer"] == "procedural" and listed[rule]["rule"]["sender"] == "bill@p66.example"

            r = await h.put(f"/api/memories/{rule}", json={"layer": "procedural", "sender": "p66.example",
                                                           "category": "帳單"})
            assert r.status_code == 200
            new = r.json()["id"]
            assert await statuses(maker, rule, new) == {rule: "archived", new: "confirmed"}
            async with maker() as s:
                assert (await s.get(MemoryItem, new)).content.startswith("寄件網域是 p66.example")
            assert (await h.put(f"/api/memories/{new}", json={"layer": "semantic", "subject": "a",
                                                              "content": "b"})).status_code == 409
            assert (await h.put(f"/api/memories/{new}", json={"layer": "procedural", "sender": "壞掉"})).status_code == 422
            assert (await h.put(f"/api/memories/{new}", json={"layer": "nope"})).status_code == 422
            assert (await h.post(f"/api/memories/{new}/mute")).status_code == 204
            assert (await h.post(f"/api/memories/{new}/mute")).status_code == 409
            assert (await h.delete(f"/api/memories/{new}")).status_code == 204
            assert (await h.delete(f"/api/memories/{new}")).status_code == 404

            assert any(e["id"] == eid for e in (await h.get("/api/episodes")).json()["items"])
            assert (await h.post(f"/api/episodes/{eid}/mute")).status_code == 204
            assert (await h.post(f"/api/episodes/{eid}/edit")).status_code == 404
            assert (await h.delete(f"/api/episodes/{eid}")).status_code == 204
            assert (await h.delete(f"/api/episodes/{eid}")).status_code == 404
        assert await statuses(maker, rule, new) == {}

    with_db(test)


@needs_db
def test_current_follows_edits_and_reports_how_it_ended():
    """對話內確認卡（#103）：工具結果裡的 ID 跟到最新版本，不在了就回最後的動作。"""
    async def test(maker):
        store = MemoryStore(maker, FakeEmbedder(), now=lambda: NOW)

        async def now(mid):
            (x,) = await store.current([mid])
            return (x["item"]["id"], x["item"]["status"]) if x["item"] else x["ended"]

        old = (await store.propose(proposal(), direct=True, source_ref=None, reason="r")).memory_id
        cand = (await store.propose(proposal(content="王經理偏好輕鬆語氣。", replaces=old), direct=False,
                                    source_ref=None, reason="r")).memory_id
        assert await now(cand) == (cand, "candidate")
        assert await now(old) == (old, "confirmed")  # 待確認的取代還沒生效
        edited = await store.edit(cand, proposal(content="王經理對內輕鬆、對外正式。"))
        assert await now(cand) == (edited, "confirmed")  # 待確認改過：新版本的 replaces 不指向它，靠 edit 事件
        assert await now(old) == (edited, "confirmed")
        await store.undo(edited)
        assert await now(cand) == "undo"
        assert await now(old) == (old, "confirmed")

        again = await store.edit(old, proposal(content="王經理偏好正式語氣，署名用全名。"))
        assert await now(old) == (again, "confirmed")
        await store.mute(again)
        assert await now(old) == (again, "muted")

        lone = (await store.propose(proposal("台電", "台電的信歸帳單。"), direct=False, source_ref=None,
                                    reason="r")).memory_id
        await store.reject(lone)
        assert await now(lone) == "reject"
        await store.delete(again)
        assert await now(old) == "delete"

        chat, _ = service(maker, ScriptedAdapter([]))
        app = FastAPI()

        async def menu():
            return {"modes": []}

        mount(app, chat, menu, memory=store)
        async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://127.0.0.1:8100") as h:
            r = await h.get(f"/api/memories/current?ids={lone},{old}")
            assert [(x["id"], x["ended"]) for x in r.json()["items"]] == [(lone, "reject"), (old, "delete")]
            assert (await h.get("/api/memories/current?ids=1;2")).status_code == 422

    with_db(test)
