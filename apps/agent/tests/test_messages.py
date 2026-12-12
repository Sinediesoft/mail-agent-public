import pytest
from pydantic import TypeAdapter, ValidationError

from agent.providers.messages import (
    ImageBlock,
    Message,
    ProviderData,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
    ToolResultBlock,
    for_provider,
    validate_conversation,
)

GEMINI_SIG = ProviderData(provider="gemini", data={"thought_signature": "sig-g"})
CLAUDE_SIG = ProviderData(provider="anthropic", data={"signature": "sig-a"})


def _tool_loop(call_provider_data: ProviderData | None, thinking_from: ProviderData | None) -> list[Message]:
    assistant_blocks = []
    if thinking_from:
        assistant_blocks.append(ThinkingBlock(text="", provider_data=thinking_from))
    assistant_blocks.append(
        ToolCallBlock(id="call_1", name="search_emails", arguments={"query": "報價"}, provider_data=call_provider_data)
    )
    return [
        Message.user("幫我找報價的信"),
        Message(role="assistant", content=assistant_blocks),
        Message(role="user", content=[ToolResultBlock(call_id="call_1", content=[TextBlock(text="[]")])]),
        Message(role="assistant", content=[TextBlock(text="沒有找到。")]),
    ]


def test_json_round_trip_keeps_block_types():
    messages = _tool_loop(GEMINI_SIG, CLAUDE_SIG)
    adapter = TypeAdapter(list[Message])
    restored = adapter.validate_json(adapter.dump_json(messages))
    assert restored == messages
    assert isinstance(restored[1].content[1], ToolCallBlock)


def test_role_rules():
    with pytest.raises(ValidationError):
        Message(role="user", content=[ToolCallBlock(id="x", name="n", arguments={})])
    with pytest.raises(ValidationError):
        Message(role="assistant", content=[ToolResultBlock(call_id="x", content=[])])


def test_image_needs_exactly_one_source():
    ImageBlock(media_type="image/png", url="https://example.com/a.png")
    with pytest.raises(ValidationError):
        ImageBlock(media_type="image/png")
    with pytest.raises(ValidationError):
        ImageBlock(media_type="image/png", data="AAAA", url="https://example.com/a.png")


def test_validate_conversation_pairs_calls_and_results():
    validate_conversation(_tool_loop(None, None))

    broken = _tool_loop(None, None)
    broken[2] = Message.user("沒附結果")
    with pytest.raises(ValueError, match="缺"):
        validate_conversation(broken)


def test_same_provider_keeps_signatures():
    messages = _tool_loop(GEMINI_SIG, None)
    assert for_provider(messages, "gemini") == messages


def test_switching_provider_drops_foreign_thinking_and_signatures():
    messages = _tool_loop(GEMINI_SIG, CLAUDE_SIG)

    to_ollama = for_provider(messages, "ollama")
    assistant = to_ollama[1]
    assert [b.type for b in assistant.content] == ["tool_call"]  # Claude 的思考被移除
    assert assistant.tool_calls[0].provider_data is None  # Gemini 的簽章被丟掉
    assert assistant.tool_calls[0].arguments == {"query": "報價"}  # 工具呼叫本身保留

    to_claude = for_provider(messages, "anthropic")
    assert to_claude[1].content[0] == ThinkingBlock(text="", provider_data=CLAUDE_SIG)
    assert to_claude[1].tool_calls[0].provider_data is None
    validate_conversation(to_claude)
