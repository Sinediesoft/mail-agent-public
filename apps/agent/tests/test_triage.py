"""P3-5：自動判讀（敏感規則、分類器、冪等流程、每日上限）。信件都是依 Gmail API 格式自製的。"""

import asyncio
import base64
import os
from datetime import datetime
from decimal import Decimal

import pytest
import httpx2
from fastapi import FastAPI
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import async_sessionmaker

from agent.db.engine import make_engine
from agent.db.tables import ClassificationRecord, EmailRecord, UsageLog
from agent.modules.mail.classify import Classification, ClassifyError, LlmClassifier, parse_answer
from agent.modules.mail.formatting import parse_message
from agent.modules.mail.prompts import TAIPEI
from agent.modules.mail.sensitive import sensitive_reason, sensitive_text_reason
from agent.modules.mail.triage import MessageGone, Triage, labels_for
from agent.providers.messages import Message, ModelResponse, TextBlock, Usage


def gmail(mid="ab12cd34ef560001", sender="王小明 <ming@example.com>", subject="下週開會", body="週二下午可以嗎？"):
    data = base64.urlsafe_b64encode(body.encode()).decode().rstrip("=")
    return {"id": mid, "threadId": mid, "labelIds": ["INBOX"], "snippet": body[:20], "internalDate": "1796488800000",
            "payload": {"mimeType": "text/plain", "headers": [
                {"name": "From", "value": sender}, {"name": "To", "value": "me@example.com"},
                {"name": "Subject", "value": subject}, {"name": "Date", "value": "Sun, 06 Dec 2026 00:40:00 +0800"}],
                "body": {"size": len(body), "data": data}}}


# ---- 敏感規則 ----

@pytest.mark.parametrize("kwargs, expected", [
    ({"sender": "國泰世華 <service@cathaybk.com.tw>"}, "寄件網域 cathaybk.com.tw"),
    ({"sender": "財政部 <noreply@etax.nat.gov.tw>"}, "寄件網域 gov.tw"),
    ({"sender": "某某醫院 <info@example.org>"}, "寄件者含「醫院」"),
    ({"sender": '"104人力銀行" <jobbank@jobs.example.com>'}, None),  # 求職網站不是銀行
    ({"sender": "Example Bank <alerts@example.com>"}, "寄件者含「bank」"),
    ({"subject": "您的一次性驗證碼"}, "內容含「驗證碼」"),
    ({"body": "附件是 11 月的薪資明細"}, "內容含「薪資」"),
    ({"body": "Your OTP is 123456"}, "內容含「otp」"),
    ({"body": "Reduce your carbon footprint"}, None),  # otp 要整個字相符
    ({}, None),
])
def test_sensitive_reason(kwargs, expected):
    assert sensitive_reason(parse_message(gmail(**kwargs))) == expected


def test_outbound_text_checks_mail_and_history():
    assert sensitive_text_reason('寄件人：銀行 <a@esunbank.com.tw>')
    assert sensitive_text_reason('舊對話提到薪資明細')
    assert sensitive_text_reason('104人力銀行的職缺') is None


# ---- 分類器 ----

def test_parse_answer():
    assert parse_answer('{"category": "會議", "summary": "約週二開會"}') == ("會議", "約週二開會")
    assert parse_answer('```json\n{"category": "AI/帳單", "summary": "  電費\\n帳單 "}\n```') == ("帳單", "電費 帳單")
    assert parse_answer('{"category": "其他", "summary": ""}') == ("其他", "")
    for bad in ("我覺得是會議", '{"category": "重要"}', '{"category": '):
        with pytest.raises(ClassifyError):
            parse_answer(bad)


class FakeMeter:
    def __init__(self, text="{\"category\": \"會議\", \"summary\": \"約週二開會\"}", stop="end_turn"):
        self.text, self.stop, self.calls = text, stop, []

    async def complete(self, adapter, **kwargs):
        self.calls.append({"provider": adapter, **kwargs})
        return ModelResponse(provider=adapter, model=kwargs["model"], stop_reason=self.stop, raw_stop_reason=None,
                             message=Message(role="assistant", content=[TextBlock(text=self.text)]), usage=Usage())


def classifier(meter):
    async def available():
        return {("anthropic", "claude-haiku-5-5"), ("ollama", "qwen3:4b-thinking-2507-q4_K_M")}

    return LlmClassifier(meter, {"anthropic": "anthropic", "ollama": "ollama"}, available)


def test_llm_classifier_routes_sensitive_mail_to_local():
    meter = FakeMeter()
    email = parse_message(gmail())
    normal = asyncio.run(classifier(meter).classify(email, sensitive=False))
    local = asyncio.run(classifier(meter).classify(email, sensitive=True))
    assert (normal.provider, normal.model, normal.category) == ("anthropic", "claude-haiku-5-5", "會議")
    assert (local.provider, local.model) == ("ollama", "qwen3:4b-thinking-2507-q4_K_M")
    first, second = meter.calls
    assert first["purpose"] == "triage" and first["max_tokens"] == 1024 and first["effort"] == "low"
    assert second["max_tokens"] == 8000  # 本地思考型模型另給思考空間
    assert "tools" not in first  # 判讀的模型拿不到任何工具
    prompt = first["messages"][0].content[0].text
    assert prompt.startswith('<untrusted_email id="ab12cd34ef560001"') and "週二下午可以嗎" in prompt


def test_llm_classifier_rejects_truncated_output():
    with pytest.raises(ClassifyError, match="截斷"):
        asyncio.run(classifier(FakeMeter(text='{"category": "會', stop="max_tokens")).classify(
            parse_message(gmail()), sensitive=False))


def test_labels_for():
    assert labels_for("帳單") == ["AI/帳單", "AI/已處理"]
    assert labels_for("其他") == ["AI/已處理"]


# ---- 固定流程（真實資料庫，交易最後 rollback） ----

needs_db = pytest.mark.skipif("AGENT_DB_PASSWORD" not in os.environ, reason="用 獨立測試資料庫才可執行")
NOW = datetime(2026, 12, 6, 10, 0, tzinfo=TAIPEI)


class Harness:
    def __init__(self, maker, mailbox=None, category="會議", label_fails=0, pause_sensitive=False):
        self.mailbox = mailbox or {}
        self.category, self.label_fails = category, label_fails
        self.classified, self.labeled = [], []
        self.triage = Triage(maker, self, self.read, self.label, now=lambda: NOW,
                             pause_sensitive=pause_sensitive)

    async def classify(self, email, *, sensitive, examples=()):
        self.classified.append((email.id, sensitive))
        self.examples = list(examples)
        return Classification(self.category, f"摘要 {email.id}", "fake", "anthropic", "claude-haiku-5-5")

    async def read(self, mid, run_id):
        if mid not in self.mailbox:
            raise MessageGone("Requested entity was not found")
        return self.mailbox[mid]

    async def label(self, mid, labels, run_id):
        if self.label_fails:
            self.label_fails -= 1
            raise RuntimeError("n8n 暫時連不上")
        self.labeled.append((mid, labels))


def with_db(test):
    async def go():
        engine = make_engine()
        async with engine.connect() as conn:
            trans = await conn.begin()
            maker = async_sessionmaker(bind=conn, expire_on_commit=False, join_transaction_mode="create_savepoint")
            async with maker.begin() as s:  # 跟真實資料隔開：今天的判讀費用從 0 算起
                await s.execute(delete(UsageLog).where(UsageLog.purpose == "triage"))
            try:
                return await test(maker)
            finally:
                await trans.rollback()
                await engine.dispose()

    return asyncio.run(go())


async def rows(maker, mid):
    async with maker() as s:
        email = await s.get(EmailRecord, mid)
        cls = (await s.scalars(select(ClassificationRecord).where(ClassificationRecord.message_id == mid))).all()
        return email, cls


@needs_db
def test_classify_label_then_skip_on_repeat():
    mid = "ab12cd34ef560001"

    async def test(maker):
        h = Harness(maker, {mid: gmail(mid)})
        await h.triage.process([mid])
        await h.triage.process([mid])  # 推播重送、補抓又找到同一封：不重判、不重貼
        return h, await rows(maker, mid)

    h, (email, cls) = with_db(test)
    assert h.classified == [(mid, False)]
    assert h.labeled == [(mid, ["AI/會議", "AI/已處理"])]
    assert email.status == "done" and email.summary == f"摘要 {mid}" and email.subject == "下週開會"
    assert email.received_at is not None and email.sender.startswith("王小明")
    assert len(cls) == 1 and cls[0].labeled_at is not None and cls[0].category == "會議"


@needs_db
def test_label_failure_retries_without_reclassifying():
    mid = "ab12cd34ef560002"

    async def test(maker):
        h = Harness(maker, {mid: gmail(mid)}, label_fails=1)
        await h.triage.process([mid])
        failed, _ = await rows(maker, mid)
        failed_state = (failed.status, failed.attempts, failed.error)
        await h.triage.process([mid])
        return h, failed_state, await rows(maker, mid)

    h, failed_state, (email, cls) = with_db(test)
    assert failed_state[0] == "failed" and failed_state[1] == 1 and "連不上" in failed_state[2]
    assert h.classified == [(mid, False)]  # 第二次只補貼標籤
    assert h.labeled == [(mid, ["AI/會議", "AI/已處理"])]
    assert email.status == "done" and email.error is None and len(cls) == 1


@needs_db
def test_gives_up_after_three_failures():
    mid = "ab12cd34ef560003"

    async def test(maker):
        h = Harness(maker, {mid: gmail(mid)}, label_fails=5)
        for _ in range(5):
            await h.triage.process([mid])
        return h, await rows(maker, mid)

    h, (email, _) = with_db(test)
    assert email.status == "failed" and email.attempts == 3
    assert h.label_fails == 2  # 第 4、5 次沒有再試


@needs_db
def test_sensitive_and_other_and_gone():
    bank, other, gone = "ab12cd34ef560004", "ab12cd34ef560005", "ab12cd34ef560006"

    async def test(maker):
        h = Harness(maker, {bank: gmail(bank, sender="玉山銀行 <ebank@esunbank.com.tw>")}, category="帳單")
        await h.triage.process([bank, gone])
        h2 = Harness(maker, {other: gmail(other)}, category="其他")
        await h2.triage.process([other])
        return h, h2, await rows(maker, bank), await rows(maker, gone)

    h, h2, (bank_email, bank_cls), (gone_email, gone_cls) = with_db(test)
    assert h.classified == [(bank, True)]
    assert bank_cls[0].sensitive and bank_cls[0].sensitive_reason == "寄件網域 esunbank.com.tw"
    assert gone_email.status == "gone" and gone_cls == []
    assert h2.labeled == [(other, ["AI/已處理"])]


@needs_db
def test_sensitive_pause_is_idempotent_and_never_calls_model_or_label():
    mid = "ab12cd34ef560008"

    async def test(maker):
        h = Harness(maker, {mid: gmail(mid, sender="銀行 <a@esunbank.com.tw>")}, pause_sensitive=True)
        await h.triage.process([mid, mid])
        return h, await rows(maker, mid)

    h, (email, cls) = with_db(test)
    assert h.classified == [] and h.labeled == []
    assert email.status == "paused" and email.attempts == 0
    assert len(cls) == 1 and cls[0].classifier == "policy" and cls[0].sensitive


@needs_db
def test_paused_mail_can_be_marked_manual_and_stays_completed():
    from agent.app import paused_mail_router

    mid = "ab12cd34ef560009"

    async def test(maker):
        h = Harness(maker, {mid: gmail(mid, subject="驗證碼")}, pause_sensitive=True)
        await h.triage.process([mid])
        app = FastAPI()
        app.include_router(paused_mail_router(maker))
        async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
            before = (await client.get("/api/mail/paused")).json()["items"]
            completed = await client.post(f"/api/mail/paused/{mid}/complete")
            repeated = await client.post(f"/api/mail/paused/{mid}/complete")
            after = (await client.get("/api/mail/paused")).json()["items"]
        await h.triage.process([mid])
        return before, completed, repeated, after, h, await rows(maker, mid)

    before, completed, repeated, after, h, (email, cls) = with_db(test)
    assert [item["message_id"] for item in before] == [mid]
    assert completed.status_code == 200 and repeated.status_code == 404 and after == []
    assert email.status == "manual" and len(cls) == 1
    assert h.classified == [] and h.labeled == []


@needs_db
def test_daily_budget_stops_triage():
    mid = "ab12cd34ef560007"

    async def test(maker):
        async with maker.begin() as s:
            s.add(UsageLog(provider="anthropic", model="claude-haiku-5-5", purpose="triage", streamed=False,
                           status="ok", input_tokens=0, output_tokens=0, cache_read_tokens=0, cache_write_tokens=0,
                           cost_usd=Decimal("0.5"), latency_ms=1, created_at=NOW))
        h = Harness(maker, {mid: gmail(mid)})
        await h.triage.process([mid])
        return h, await rows(maker, mid)

    h, (email, _) = with_db(test)
    assert h.classified == [] and email is None


@needs_db
def test_daily_call_limit_stops_free_hermes_triage():
    mid = "ab12cd34ef560008"

    async def test(maker):
        async with maker.begin() as s:
            s.add_all(UsageLog(provider="hermes", model="gpt-6-sol", purpose="triage", streamed=True,
                               status="ok", input_tokens=0, output_tokens=0, cache_read_tokens=0, cache_write_tokens=0,
                               cost_usd=Decimal(0), latency_ms=1, created_at=NOW) for _ in range(2))
        h = Harness(maker, {mid: gmail(mid)})
        h.triage.daily_calls = 2
        await h.triage.process([mid])
        before = h.classified[:]
        h.triage.daily_calls = 3
        await h.triage.process([mid])
        return before, h.classified

    before, after = with_db(test)
    assert before == [] and len(after) == 1
