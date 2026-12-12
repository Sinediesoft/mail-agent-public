"""P3-4：內部入口的 HMAC 驗證與分派。"""

import asyncio
import json

import httpx2

from agent.core.server import Routes, create_app
from agent.core.signing import SIGNATURE_HEADER, TIMESTAMP_HEADER, check, sign

SECRET = b"test-secret"
NOW = 1_765_000_000


def headers(body: bytes, ts: int = NOW, secret: bytes = SECRET) -> dict[str, str]:
    return {TIMESTAMP_HEADER: str(ts), SIGNATURE_HEADER: sign(secret, ts, body), "Content-Type": "application/json"}


def test_check():
    body = b'{"historyId":"1"}'
    sig = sign(SECRET, NOW, body)
    assert check(SECRET, str(NOW), sig, body, NOW + 299) is None
    assert check(SECRET, str(NOW), sig, body, NOW + 301) is not None  # 過期，擋重播
    assert check(SECRET, str(NOW), sig, body + b" ", NOW) == "簽章不符"  # body 被改
    assert check(b"other", str(NOW), sig, body, NOW) == "簽章不符"
    assert check(SECRET, None, sig, body, NOW) == "缺少簽章標頭"
    assert check(SECRET, "abc", sig, body, NOW) == "時間戳格式錯誤"


class Recorder:
    def __init__(self):
        self.calls = []

    def handler(self, name):
        async def handle(payload):
            self.calls.append((name, dict(payload)))
        return handle


def run(requests):
    """requests：[(path, body, headers)] → [(status, json)]，並回傳處理函式收到的呼叫。"""
    rec = Recorder()
    app = create_app(Routes(events={"email": rec.handler("email")}, jobs={"backfill": rec.handler("backfill")}),
                     SECRET, clock=lambda: NOW)

    async def go():
        async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
            out = []
            for path, body, hdrs in requests:
                r = await client.post(path, content=body, headers=hdrs)
                out.append((r.status_code, r.json()))
            await app.state.background.drain()
            return out

    return asyncio.run(go()), rec.calls


def test_signed_event_is_accepted_and_dispatched():
    body = json.dumps({"emailAddress": "me@example.com", "historyId": "1722770"}).encode()
    (resp,), calls = run([("/internal/events/email", body, headers(body))])
    assert resp == (202, {"accepted": True})
    assert calls == [("email", {"emailAddress": "me@example.com", "historyId": "1722770"})]


def test_job_with_empty_body():
    (resp,), calls = run([("/internal/jobs/backfill", b"", headers(b""))])
    assert resp[0] == 202
    assert calls == [("backfill", {})]


def test_rejects_bad_requests_without_running_handlers():
    body = b'{"historyId":"1"}'
    results, calls = run([
        ("/internal/events/email", body, {"Content-Type": "application/json"}),  # 沒簽章
        ("/internal/events/email", body, headers(body, secret=b"wrong")),  # 簽錯
        ("/internal/events/email", body, headers(body, ts=NOW - 600)),  # 舊請求重播
        ("/internal/events/email", body + b"x", headers(body)),  # body 被改過
        ("/internal/events/line", body, headers(body)),  # 沒登記的來源
        ("/internal/other/email", body, headers(body)),  # 不是 events／jobs
        ("/internal/events/email", b"[1]", headers(b"[1]")),  # 不是物件
    ])
    assert [status for status, _ in results] == [401, 401, 401, 401, 404, 422, 400]
    assert calls == []


def test_handler_failure_does_not_break_the_service():
    async def boom(_):
        raise RuntimeError("n8n 沒開")

    app = create_app(Routes(events={"email": boom}), SECRET, clock=lambda: NOW)
    body = b"{}"

    async def go():
        async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
            first = await client.post("/internal/events/email", content=body, headers=headers(body))
            await app.state.background.drain()
            second = await client.get("/healthz")
            return first.status_code, second.json()

    assert asyncio.run(go()) == (202, {"ok": True})
