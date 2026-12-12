"""P3-6：評估測試集的取樣、存取、計分，以及 Jev 分類器（假的 HTTP，不連外）。"""

import asyncio
import base64
import json
from decimal import Decimal

import httpx2
import pytest

from agent.modules.mail.classify import ClassifyError
from agent.modules.mail.evals import Row, cascade, load_labels, sample_ids, save_labels, score
from agent.modules.mail.formatting import parse_message
from agent.modules.mail.jev import CRITERIA, ENDPOINT, MODEL, JevClassifier, SensitiveNotAllowed, build_request


def email():
    body = base64.urlsafe_b64encode("您的訂單已出貨".encode()).decode()
    return parse_message({"id": "ab12cd34ef560001", "threadId": "ab12cd34ef560001", "labelIds": ["INBOX"],
                          "payload": {"mimeType": "text/plain", "headers": [
                              {"name": "From", "value": "商店 <shop@example.com>"},
                              {"name": "Subject", "value": "出貨通知"}], "body": {"data": body}}})


def test_sample_is_reproducible_and_bounded():
    ids = [f"id{i:03d}" for i in range(300)]
    assert sample_ids(ids, 100) == sample_ids(list(reversed(ids)), 100)
    assert len(set(sample_ids(ids, 100))) == 100
    assert sorted(sample_ids(ids[:80], 100)) == ids[:80]  # 不夠就全拿


def test_labels_roundtrip_private(tmp_path):
    save_labels({"a": "帳單", "b": "skip", "c": "其他"}, tmp_path)
    assert load_labels(tmp_path) == {"a": "帳單", "b": "skip", "c": "其他"}
    assert oct((tmp_path / "labels.json").stat().st_mode & 0o777) == "0o600"
    with pytest.raises(ValueError):
        save_labels({"a": "重要"}, tmp_path)


def test_score_counts_errors_and_skips():
    s = score([
        Row("1", "帳單", "帳單", 0.95), Row("2", "帳單", "通知", 0.55), Row("3", "會議", "會議", 0.8),
        Row("4", "通知", None), Row("5", "skip", "通知"),
    ])
    assert (s.n, s.correct, s.errors) == (4, 2, 1) and s.accuracy == 0.5
    assert s.by_category == {"會議": (1, 1), "帳單": (1, 2), "通知": (0, 1)}
    assert s.confusion == {("帳單", "通知"): 1, ("通知", "（錯誤）"): 1}
    assert s.calibration == [("0.5–0.7", 0, 1), ("0.7–0.9", 1, 1), ("0.9–1.0", 1, 1)]


def test_cascade_uses_fallback_below_threshold():
    jev = {"1": Row("1", "帳單", "帳單", 0.9), "2": Row("2", "會議", "通知", 0.4), "3": Row("3", "其他", None)}
    haiku = {"1": Row("1", "帳單", "通知"), "2": Row("2", "會議", "會議"), "3": Row("3", "其他", "其他")}
    rows, by_jev = cascade(jev, haiku, 0.7)
    assert by_jev == 1 and [r.pred for r in rows] == ["帳單", "會議", "其他"]


def test_jev_request_shape():
    req = build_request(email())
    assert req["model"] == MODEL == "jev-1.14.0"
    q = req["questions"]["category"]
    assert q["type"] == "choice" and set(q["criteria"]) == set(CRITERIA) and "其他" in q["criteria"]
    assert req["state"].startswith('<untrusted_email id="ab12cd34ef560001"') and "出貨" in req["state"]


def run_jev(handler, *, sensitive=False):
    seen = []

    def wrapped(request):
        seen.append(request)
        return handler(request)

    jev = JevClassifier(api_key="test-key", http=httpx2.AsyncClient(transport=httpx2.MockTransport(wrapped)))
    return asyncio.run(jev.classify(email(), sensitive=sensitive)), jev, seen


def test_jev_classifier_parses_answer():
    def ok(request):
        body = json.loads(request.content)
        assert body["questions"]["category"]["type"] == "choice"
        return httpx2.Response(200, json={"model": "jev-1.14.0", "usage": {"input_tokens": 1500, "output_tokens": 1},
                                          "answers": {"category": {"type": "choice", "choice": "通知", "confidence": 0.83,
                                                                   "probabilities": {"通知": 0.9, "電子報": 0.1}}}})

    c, jev, seen = run_jev(ok)
    assert (c.category, c.classifier, c.model, c.confidence) == ("通知", "jev", "jev-1.14.0", Decimal("0.83"))
    assert str(seen[0].url) == ENDPOINT and seen[0].headers["authorization"] == "Bearer test-key"
    assert jev.last.probabilities == {"通知": 0.9, "電子報": 0.1} and jev.last.cost_usd == Decimal("0.000063")


def test_jev_never_sends_sensitive_mail():
    with pytest.raises(SensitiveNotAllowed):
        run_jev(lambda r: httpx2.Response(200, json={}), sensitive=True)


@pytest.mark.parametrize("response", [
    httpx2.Response(429, json={"error": "rate limited"}),
    httpx2.Response(200, json={"answers": {}}),
    httpx2.Response(200, json={"answers": {"category": {"choice": "重要"}}}),
])
def test_jev_bad_responses_raise(response):
    with pytest.raises(ClassifyError):
        run_jev(lambda r: response)
