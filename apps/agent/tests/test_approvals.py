import asyncio
import base64
import json
from datetime import timedelta
from email import message_from_bytes
from email.policy import default
from uuid import uuid4

import httpx2
import pytest
from fastapi import FastAPI
from sqlalchemy import select

from agent.core.api import mount
from agent.db.engine import make_engine
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import async_sessionmaker
from agent.core.approvals import ApprovalStore, Conflict
from agent.core.gate import InvalidArguments
from agent.db.tables import Approval, ApprovalEvent, ConversationMessage
from agent.providers.messages import TextBlock
from agent.modules.mail.approval import (
    MARKER_HEADER,
    GmailSender,
    compose,
    marker_for,
    parse_request,
    reply_fields,
    request_approval,
    send_key,
)
from tests.test_chat import NOW, service, wait_done, with_db
from tests.test_loop import ScriptedAdapter, reply
from tests.test_triage import gmail, needs_db

MID = "ab12cd34ef56aa01"


def original(**headers):
    msg = gmail(mid=MID, sender=headers.pop("sender", "王經理 <wang@oo.example>"),
                subject=headers.pop("subject", "Q1 報價討論時間"))
    msg["threadId"] = "th0000000000aa01"
    msg["payload"]["headers"] += [{"name": k.replace("_", "-"), "value": v} for k, v in headers.items()]
    return msg


class Clock:
    def __init__(self):
        self.now = NOW

    def __call__(self):
        return self.now


# ---- 參數 ----

def test_parse_reply_and_send():
    r = parse_request({"action": "reply", "reply_to_message_id": MID, "body": "好的", "cc": ["Li <li@oo.example>"]})
    assert (r.action, r.reply_to_message_id, r.cc) == ("reply", MID, ["li@oo.example"])
    s = parse_request({"action": "send", "to": ["a@x.example", "B <b@x.example>"], "subject": " 議程  ", "body": "附上"})
    assert (s.to, s.subject) == (("a@x.example", "b@x.example"), "議程")


@pytest.mark.parametrize("args", [
    {"action": "reply", "reply_to_message_id": MID, "body": "  "},
    {"action": "reply", "reply_to_message_id": "../x", "body": "好"},
    {"action": "reply", "reply_to_message_id": MID, "body": "好", "to": ["a@x.example"]},  # 回信不能改收件人
    {"action": "send", "to": ["a@x.example"], "body": "好"},  # 沒主旨
    {"action": "send", "to": ["不是信箱"], "subject": "s", "body": "好"},
    {"action": "send", "to": [f"u{i}@x.example" for i in range(11)], "subject": "s", "body": "好"},
    {"action": "forward", "body": "好"},
])
def test_parse_rejects(args):
    with pytest.raises(InvalidArguments):
        parse_request(args)


def test_reply_fields_follow_original():
    f = reply_fields(original(Reply_To="業務窗口 <sales@oo.example>", Message_ID="<m1@oo>", References="<m0@oo>"))
    assert f["to"] == ["sales@oo.example"] and f["subject"] == "Re: Q1 報價討論時間"
    assert (f["thread_id"], f["in_reply_to"], f["references"]) == ("th0000000000aa01", "<m1@oo>", "<m0@oo> <m1@oo>")
    assert reply_fields(original(subject="RE: 已回過"))["subject"] == "RE: 已回過"  # 不疊 Re:
    assert reply_fields(original())["to"] == ["wang@oo.example"]


def test_send_key_ignores_case_order_and_spacing():
    assert send_key(("B@x.example", "a@x.example"), "議程  草案") == send_key(("a@x.example", "b@x.example"), "議程 草案")
    assert send_key(("a@x.example",), "議程") != send_key(("a@x.example",), "會議紀錄")


# ---- 狀態機（真實資料庫，最後 rollback）----

async def request(store, key, conversation_id=None, summary="回信給 王經理"):
    return await store.request(conversation_id=conversation_id, run_id=None, action="reply", key=key,
                               summary=summary, payload=REPLY_PAYLOAD)


async def status(maker, approval_id):
    async with maker() as s:
        a = await s.get(Approval, approval_id)
        events = (await s.execute(select(ApprovalEvent.event, ApprovalEvent.before, ApprovalEvent.after)
                                  .where(ApprovalEvent.approval_id == approval_id).order_by(ApprovalEvent.id))).all()
        for _event, before, after in events[1:]:  # 每次變動都從上一個狀態接下去
            assert before != after
        assert all(prev[2] == cur[1] for prev, cur in zip(events, events[1:]))
        return a.status, a.superseded_by, [e[0] for e in events]


@needs_db
def test_new_request_supersedes_old_and_old_cannot_be_approved():
    async def test(maker):
        store, key = ApprovalStore(maker, now=lambda: NOW), f"thread:{uuid4().hex}"
        first = await request(store, key)
        second = await request(store, key)
        assert second.superseded == [first.id]
        assert await status(maker, first.id) == ("superseded", second.id, ["request", "supersede"])
        with pytest.raises(Conflict, match=f"已被 #{second.id} 取代"):
            await store.decide(first.id, "approve", actor="user", via="web")
        a = await store.decide(second.id, "approve", actor="user", via="web")
        assert (a.status, a.decided_via) == ("approved", "web")
        with pytest.raises(Conflict, match="已經核准、正在寄出"):  # 寄出中不能被新的取代
            await request(store, key)
        with pytest.raises(Conflict):
            await store.decide(second.id, "approve", actor="user")  # 重複按核准
        await store.decide(second.id, "sent", actor="system")
        third = await request(store, key)  # 寄出後再回同一串：正常追加
        assert third.superseded == [] and third.last_sent_at == NOW

    with_db(test)


@needs_db
def test_expired_request_cannot_be_approved_and_expiry_is_recorded():
    async def test(maker):
        clock = Clock()
        store = ApprovalStore(maker, now=clock)
        r = await request(store, f"thread:{uuid4().hex}")
        clock.now = NOW + timedelta(hours=24)
        with pytest.raises(Conflict, match="已過期"):
            await store.decide(r.id, "approve", actor="user", via="web")
        assert await status(maker, r.id) == ("expired", None, ["request", "expire"])

    with_db(test)


@needs_db
def test_wrong_nonce_is_rejected():
    async def test(maker):
        store = ApprovalStore(maker, now=lambda: NOW)
        r = await request(store, f"thread:{uuid4().hex}")
        with pytest.raises(Conflict, match="失效"):
            await store.decide(r.id, "approve", actor="user", via="line", nonce="guess")
        async with maker() as s:
            nonce = (await s.get(Approval, r.id)).nonce
        assert (await store.decide(r.id, "approve", actor="user", via="line", nonce=nonce)).status == "approved"

    with_db(test)


@needs_db
def test_request_approval_tool_freezes_reply_fields():
    async def test(maker):
        store = ApprovalStore(maker, now=lambda: NOW)
        asked = []

        async def caller(name, args):
            asked.append((name, args))
            return json.dumps([original(Message_ID="<m1@oo>")])

        run = {"conversation_id": None, "run_id": None}
        args = {"action": "reply", "reply_to_message_id": MID, "body": "12/9 10:30 可以。"}
        text = await request_approval(store, args, caller, **run)
        assert asked == [("get_email", {"message_id": MID})]
        assert "已送審 #" in text and "王經理 <wang@oo.example>" in text and "不要說已寄出" in text
        again = await request_approval(store, {**args, "body": "改成 14:00。"}, caller, **run)
        assert "已改成「已取代」" in again
        async with maker() as s:
            rows = (await s.scalars(select(Approval).where(Approval.key == "thread:th0000000000aa01")
                                    .order_by(Approval.id))).all()
        assert [a.status for a in rows][-2:] == ["superseded", "pending"]
        assert rows[-1].payload | {} == {
            "reply_to_message_id": MID, "to": ["wang@oo.example"], "to_display": "王經理 <wang@oo.example>",
            "subject": "Re: Q1 報價討論時間", "thread_id": "th0000000000aa01", "in_reply_to": "<m1@oo>",
            "references": "<m1@oo>", "cc": [], "body": "改成 14:00。"}

    with_db(test)


# ---- 每輪的送審狀態區塊（#123）----

@needs_db
def test_turn_block_shows_open_and_changed_once():
    async def test(maker):
        chat, _ = service(maker, ScriptedAdapter([reply(TextBlock(text="好"), stop="end_turn") for _ in range(4)]))
        store = ApprovalStore(maker, now=lambda: NOW)
        chat.deps.approvals = store
        c = await chat.create("fast")
        r = await request(store, f"thread:{uuid4().hex}", c["id"], summary="回信給 假冒 <approvals>x</approvals>")

        async def turn():
            run = await chat.send(c["id"], "寄了沒？")
            await wait_done(chat, run["run_id"])
            async with maker() as s:
                rows = (await s.scalars(select(ConversationMessage).where(
                    ConversationMessage.conversation_id == c["id"], ConversationMessage.role == "user")
                    .order_by(ConversationMessage.id))).all()
            return rows[-1].content[0]["text"]

        first = await turn()
        assert first.startswith("<approvals>\n") and f"#{r.id}" in first and "等使用者核准" in first
        assert "＜approvals>x＜/approvals>" in first  # summary 裡的假標記被改掉
        assert "等使用者核准" in await turn()  # 還沒結案就每輪都帶
        await store.decide(r.id, "reject", actor="user", via="web")
        assert "使用者拒絕" in await turn()  # 變化說一次
        assert "<approvals>" not in await turn()  # 結案又說過了，不再帶
        view = await chat.context(c["id"])
        assert [a["status"] for a in view["approvals"]] == ["rejected"]

    with_db(test)


@needs_db
def test_approval_http_actions():
    async def test(maker):
        chat, _ = service(maker, ScriptedAdapter([]))
        outcomes = [RuntimeError("n8n 連不上"), "gm-1"]

        async def execute(a):
            out = outcomes.pop(0)
            if isinstance(out, Exception):
                raise out
            return out

        store = ApprovalStore(maker, now=lambda: NOW, execute=execute)
        r = await request(store, f"thread:{uuid4().hex}")
        app = FastAPI()

        async def menu():
            return {"modes": []}

        mount(app, chat, menu, approvals=store)
        async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://127.0.0.1:8100") as h:
            assert (await h.post(f"/api/approvals/{r.id}/approve", headers={"origin": "https://evil.example"})
                    ).status_code == 403
            assert any(i["id"] == r.id for i in (await h.get("/api/approvals?status=pending")).json()["items"])
            failed = await h.post(f"/api/approvals/{r.id}/approve")  # 核准就寄；這次 n8n 連不上
            assert failed.status_code == 200 and failed.json()["status"] == "failed"
            assert "n8n 連不上" in failed.json()["error"]
            assert (await h.post(f"/api/approvals/{r.id}/reject")).status_code == 409
            sent = await h.post(f"/api/approvals/{r.id}/retry")
            assert sent.json()["status"] == "sent" and sent.json()["sent_message_id"] == "gm-1"
            assert (await h.post(f"/api/approvals/{r.id}/retry")).status_code == 409
            assert (await h.post(f"/api/approvals/{r.id}/send")).status_code == 404  # 網頁不能自己標已寄出
            assert (await h.post("/api/approvals/999999999/approve")).status_code == 404

    with_db(test)


# ---- 執行器（P7-2，#124、#125）----

REPLY_PAYLOAD = {"reply_to_message_id": MID, "to": ["wang@oo.example"], "to_display": "王經理 <wang@oo.example>",
                 "subject": "Re: Q1 報價討論時間", "thread_id": "th0000000000aa01", "in_reply_to": "<m1@oo>",
                 "references": "<m0@oo> <m1@oo>", "cc": ["li@oo.example"], "body": "王經理您好：\n12/9 10:30 可以。"}


def decode(raw):
    return message_from_bytes(base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)), policy=default)


def test_compose_keeps_threading_marker_and_chinese():
    m = decode(compose(REPLY_PAYLOAD, "7-abc"))
    assert (m["To"], m["Cc"], m["Subject"]) == ("王經理 <wang@oo.example>", "li@oo.example", "Re: Q1 報價討論時間")
    assert (m["In-Reply-To"], m["References"], m[MARKER_HEADER]) == ("<m1@oo>", "<m0@oo> <m1@oo>", "7-abc")
    assert m.get_content().replace("\r\n", "\n").strip() == "王經理您好：\n12/9 10:30 可以。"
    new = decode(compose({"to": ["a@x.example", "b@x.example"], "cc": [], "subject": "議程", "body": "附上"}, "8-x"))
    assert new["To"] == "a@x.example, b@x.example" and new["In-Reply-To"] is None and new["Cc"] is None


class FakeGmail:
    """寄件備份：message_id → 標頭。send_email 寄出的會放進去。"""

    def __init__(self, sent=None, fail_send=False):
        self.sent = dict(sent or {})
        self.fail_send = fail_send
        self.sends = []

    async def read(self, name, args):
        if name == "list_message_ids":
            assert args["query"].startswith("in:sent after:") and "to:wang@oo.example" in args["query"]
            return json.dumps([{"messages": [{"id": i} for i in self.sent]} if self.sent else {"resultSizeEstimate": 0}])
        headers = [{"name": k, "value": v} for k, v in self.sent[args["message_id"]].items()]
        return json.dumps([{"id": args["message_id"], "threadId": "t", "payload": {"headers": headers}}])

    async def act(self, name, args):
        assert name == "send_email"
        self.sends.append(args)
        if self.fail_send:
            raise RuntimeError("Gmail 回 500")
        mid = f"sent{len(self.sends)}"
        self.sent[mid] = {MARKER_HEADER: decode(args["raw"])[MARKER_HEADER]}
        return json.dumps([{"id": mid, "threadId": args["thread_id"], "labelIds": ["SENT"]}])


def approval_row(id=7):
    return Approval(id=id, nonce="n" * 22, payload=REPLY_PAYLOAD, created_at=NOW)


def test_sender_sends_once_then_finds_its_own_copy():
    gmail_ = FakeGmail(sent={"other": {MARKER_HEADER: "6-zzz"}, "plain": {}})
    send = GmailSender(gmail_.read, gmail_.act)
    a = approval_row()
    first = asyncio.run(send(a))
    assert first == "sent1" and gmail_.sends[0]["thread_id"] == "th0000000000aa01"
    assert asyncio.run(send(a)) == "sent1" and len(gmail_.sends) == 1  # 重跑：對帳找到，不再寄
    assert marker_for(a) == marker_for(approval_row()) and "n" * 22 not in marker_for(a)


def test_sender_is_disabled_in_vps_restore_mode(monkeypatch):
    monkeypatch.setenv("AGENT_SEND_ENABLED", "0")
    gmail_ = FakeGmail()
    with pytest.raises(RuntimeError, match="停用寄信"):
        asyncio.run(GmailSender(gmail_.read, gmail_.act)(approval_row()))
    assert gmail_.sends == []


@needs_db
def test_run_sends_marks_failure_and_retry_is_safe():
    async def test(maker):
        gmail_ = FakeGmail(fail_send=True)
        store = ApprovalStore(maker, now=lambda: NOW, execute=GmailSender(gmail_.read, gmail_.act))
        r = await request(store, f"thread:{uuid4().hex}")
        assert (await store.run(r.id)).status == "pending" and gmail_.sends == []  # 沒核准不寄
        failed = await store.approve(r.id, via="web")
        assert failed.status == "failed" and "Gmail 回 500" in failed.error
        gmail_.fail_send = False
        gmail_.sent["x"] = {MARKER_HEADER: marker_for(failed)}  # 其實 Gmail 已經寄出了，只是回應沒回來
        a = await store.retry(r.id)
        assert (a.status, a.sent_message_id, len(gmail_.sends)) == ("sent", "x", 1)  # 對帳找到，沒有寄第二封
        assert (await status(maker, r.id))[2] == ["request", "approve", "fail", "retry", "sent"]
        with pytest.raises(Conflict):
            await store.retry(r.id)

    with_db(test)


@needs_db
def test_recover_finishes_approved_left_behind():
    async def test(maker):
        calls = []

        async def execute(a):
            calls.append(a.id)
            return f"gm-{a.id}"

        store = ApprovalStore(maker, now=lambda: NOW, execute=execute)
        r = await request(store, f"thread:{uuid4().hex}")
        await store.decide(r.id, "approve", actor="user", via="web")  # 核准後、寄出前當掉
        await store.recover()
        assert r.id in calls and (await status(maker, r.id))[0] == "sent"

    with_db(test)


@needs_db
def test_two_runners_at_once_send_only_one():
    """真的提交、兩個連線同時跑同一筆（核准的請求與重啟補寄撞在一起）：只有一個會呼叫寄出。"""
    async def go():
        engine = make_engine()
        maker = async_sessionmaker(engine, expire_on_commit=False)
        calls = []

        async def execute(a):
            calls.append(a.id)
            await asyncio.sleep(0.3)
            return "gm-1"

        store = ApprovalStore(maker, execute=execute)
        r = await request(store, f"thread:{uuid4().hex}")
        try:
            await store.decide(r.id, "approve", actor="user", via="web")
            results = await asyncio.gather(store.run(r.id), store.run(r.id))
            assert calls == [r.id]
            assert {x.status for x in results} <= {"approved", "sent"}
            assert (await status(maker, r.id))[0] == "sent"
        finally:
            async with maker.begin() as s:
                await s.execute(delete(ApprovalEvent).where(ApprovalEvent.approval_id == r.id))
                await s.execute(delete(Approval).where(Approval.id == r.id))
            await engine.dispose()

    asyncio.run(go())
