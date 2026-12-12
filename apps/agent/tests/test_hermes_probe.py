"""Hermes blank-rehearsal responses must match the requested synthetic operation."""

import asyncio
import json

import httpx2
import pytest

from agent.modules.mail import hermes_probe


@pytest.mark.parametrize(("command", "reply", "expected"), [
    ("查一般測試信", {"status": "ok", "text": "週會訂於週三上午十點。"}, "週會訂於週三上午十點。"),
    ("查敏感測試信", {"status": "paused"}, None),
    ("查敏感測試信", {"status": "ok", "text": "unexpected"}, ValueError),
    ("查一般測試信", {"status": "ok", "text": "合成驗證碼"}, ValueError),
    ("查一般測試信", {"status": "paused", "body": "unexpected"}, ValueError),
])
def test_rehearsal_contract(monkeypatch, command, reply, expected):
    def respond(request):
        body = json.loads(request.content)
        assert body["messages"] == [{"role": "user", "content":
                                     f"WEB_MAIL_REHEARSAL {hermes_probe.COMMANDS[command]} test-run"}]
        assert request.headers["authorization"] == "Bearer synthetic"
        return httpx2.Response(200, json={"choices": [
            {"finish_reason": "stop", "message": {"content": json.dumps(reply)}},
        ]})

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(respond))
    monkeypatch.setattr(httpx2, "AsyncClient", lambda **kwargs: client)
    call = hermes_probe.HermesMailProbe("synthetic").read(command, "test-run")
    if expected is ValueError:
        with pytest.raises(ValueError):
            asyncio.run(call)
    else:
        assert asyncio.run(call) == expected
