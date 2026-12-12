"""P2-7：模式解析、備援、敏感內容走本地，以及 effort 怎麼送給各家。"""

import pytest

from agent.providers import anthropic_adapter as anth
from agent.providers import openai_compat_adapter as oai
from agent.providers.messages import Message
from agent.providers.routing import NoModelAvailable, resolve

HAIKU = ("anthropic", "claude-haiku-5-5")
SONNET = ("anthropic", "claude-sonnet-5-5")
OPUS = ("anthropic", "claude-opus-5-5")
LITE = ("gemini", "gemini-3.5-flash-lite")
FLASH = ("gemini", "gemini-3.8-flash")
QWEN4B = ("ollama", "qwen3:4b-thinking-2507-q4_K_M")
QWEN8B = ("ollama", "qwen3-vl:8b-thinking")
ALL = {HAIKU, SONNET, OPUS, LITE, FLASH, QWEN4B, QWEN8B}


def key(choice):
    return (choice.provider, choice.model)


def test_each_mode_picks_its_first_model_and_effort():
    picks = {m: resolve(m, "chat", ALL) for m in ("fast", "balanced", "deep", "local")}
    assert {m: (key(c), c.effort) for m, c in picks.items()} == {
        "fast": (HAIKU, "low"),
        "balanced": (SONNET, "medium"),
        "deep": (OPUS, "xhigh"),
        "local": (QWEN4B, None),
    }


def test_skips_unconnected_provider():
    assert key(resolve("fast", "chat", ALL - {HAIKU, SONNET, OPUS})) == LITE


def test_deep_falls_back_to_balanced_with_its_effort():
    choice = resolve("deep", "planning", ALL - {OPUS, SONNET})
    assert (key(choice), choice.effort, choice.mode) == (FLASH, "medium", "balanced")


def test_local_never_falls_back_to_cloud():
    assert key(resolve("local", "chat", ALL - {QWEN4B})) == QWEN8B
    with pytest.raises(NoModelAvailable):
        resolve("local", "chat", ALL - {QWEN4B, QWEN8B})


def test_sensitive_content_always_goes_local():
    assert key(resolve("deep", "chat", ALL, sensitive=True)) == QWEN4B
    with pytest.raises(NoModelAvailable):
        resolve("fast", "triage", {HAIKU, LITE}, sensitive=True)


def test_auto_follows_purpose():
    assert key(resolve("auto", "triage", ALL)) == HAIKU
    assert key(resolve("auto", "chat", ALL)) == SONNET
    assert key(resolve("auto", "planning", ALL)) == OPUS


def test_effort_sent_per_provider():
    convo = [Message.user("hi")]
    assert anth.to_request("s", convo, None, "xhigh")["output_config"] == {"effort": "xhigh"}
    assert "output_config" not in anth.to_request("s", convo, None)
    assert oai.to_request("gemini", "s", convo, None, "xhigh")["reasoning_effort"] == "high"
    assert "reasoning_effort" not in oai.to_request("ollama", "s", convo, None, "low")
