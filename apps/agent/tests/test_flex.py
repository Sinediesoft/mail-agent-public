from urllib.parse import parse_qs

import pytest
from pydantic import ValidationError

from agent.approvals.flex import CARD_BODY_CHARS, PostbackAction, approval_card, parse_postback, postback_data

SEND = {"to": ["hr@abc.example"], "cc": ["me@example.com"], "subject": "週五面試時間", "body": "您好，\n我週五下午可以。"}
REPLY = {"to": ["wang@oo.example"], "to_display": "王經理 <wang@oo.example>", "cc": [], "subject": "Re: 報價",
         "body": "收到，謝謝。"}


def _buttons(node):
    if isinstance(node, dict):
        if node.get("type") == "button":
            yield node
        for value in node.values():
            yield from _buttons(value)
    elif isinstance(node, list):
        for item in node:
            yield from _buttons(item)


def _texts(msg):
    return [c["text"] for c in msg["contents"]["body"]["contents"] if c["type"] == "text"]


def test_card_puts_recipient_first_and_shows_the_whole_body():
    msg = approval_card(301, "n0nce-abc", "send", SEND).to_line()

    assert msg["type"] == "flex" and msg["contents"]["type"] == "bubble"
    assert "null" not in str(msg) and "None" not in str(msg)
    assert msg["contents"]["header"]["contents"][0]["text"] == "📨 需要你核准的新信 #301"
    texts = _texts(msg)
    assert texts[:3] == ["收件人：hr@abc.example", "副本：me@example.com", "主旨：週五面試時間"]
    assert SEND["body"] in texts


def test_reply_card_uses_the_original_sender_and_skips_empty_cc():
    texts = _texts(approval_card(7, "n0nce-abc", "reply", REPLY).to_line())
    assert texts[:2] == ["收件人：王經理 <wang@oo.example>", "主旨：Re: 報價"]


def test_buttons_are_approve_and_reject_with_id_and_nonce():
    msg = approval_card(301, "n0nce-abc", "send", SEND).to_line()

    acts = {}
    for button in _buttons(msg):
        action = button["action"]
        assert action["type"] == "postback"
        assert parse_postback(action["data"])[1:] == (301, "n0nce-abc")
        acts[parse_qs(action["data"])["act"][0]] = action["displayText"]
    assert acts == {"approve": "✅ 核准寄出 #301", "reject": "🙅 不寄 #301"}


def test_long_body_is_cut_with_a_pointer_to_the_web():
    body = "字" * (CARD_BODY_CHARS + 50)
    texts = _texts(approval_card(1, "n0nce-abc", "send", {**SEND, "body": body}).to_line())
    shown = next(t for t in texts if t.startswith("字"))
    assert shown.endswith("（後面還有 50 字，請到網頁看完整內容再核准）")


@pytest.mark.parametrize("data", ["", "act=edit&id=1&nonce=x", "act=approve&id=abc&nonce=x", "act=approve&id=1",
                                  "hello"])
def test_other_postbacks_are_not_approval_buttons(data):
    assert parse_postback(data) is None


def test_postback_round_trip():
    assert parse_postback(postback_data("reject", 42, "a+b/c=")) == ("reject", 42, "a+b/c=")


def test_postback_data_over_line_limit_is_rejected():
    with pytest.raises(ValidationError):
        PostbackAction(label="x", data="a" * 301)
