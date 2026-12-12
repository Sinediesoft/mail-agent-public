"""P3-3：Agent 迴圈（步數／費用上限、工具經過權限閘、對話保持完整）。"""

import asyncio
import json
from datetime import UTC, datetime
from decimal import Decimal

from agent.core.gate import Gate
from agent.core.loop import Limits, RunDone, StepStart, ToolDone, run_agent
from agent.modules.mail.sensitive import sensitive_text_reason
from agent.modules.mail.tools import RULES, TRIAGE_TOOLS
from agent.providers.messages import (
    INVALID_ARGUMENTS_KEY,
    Message,
    ModelResponse,
    StreamDone,
    TextBlock,
    TextDelta,
    ToolCallBlock,
    Usage,
    validate_conversation,
)
from agent.providers.routing import ModelChoice
from agent.providers.usage import cost_usd
from tests.test_gate import MID, endpoint_specs
from tests.test_triage import gmail

HAIKU = ModelChoice(provider="anthropic", model="claude-haiku-5-5", effort="low", mode="fast")
NOW = datetime(2026, 12, 5, tzinfo=UTC)
USAGE = Usage(input_tokens=90_000, output_tokens=1_000)


def call(name, args, i=0):
    return ToolCallBlock(id=f"toolu_{i}", name=name, arguments=args)


def reply(*blocks, stop="tool_use", usage=USAGE):
    return ModelResponse(provider="anthropic", model=HAIKU.model, message=Message(role="assistant", content=list(blocks)),
                         stop_reason=stop, raw_stop_reason=stop, usage=usage)


class ScriptedAdapter:
    provider = "anthropic"

    def __init__(self, responses):
        self.responses = list(responses)
        self.seen = []  # 每一步收到的對話長度

    async def stream(self, *, model, system, messages, tools=None, max_tokens=1024, effort=None):
        validate_conversation(messages)
        self.seen.append((len(messages), [t.name for t in tools or []]))
        response = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if response.message.text:
            yield TextDelta(text=response.message.text)
        yield StreamDone(response=response)


class PassMeter:
    async def stream(self, adapter, *, purpose, model, **kwargs):
        async for event in adapter.stream(model=model, **kwargs):
            yield event


def run(responses, limits=Limits(25, Decimal("1")), choice=HAIKU):
    adapter, records, calls = ScriptedAdapter(responses), [], []

    async def record(r):
        records.append(r)

    async def caller(name, args):
        calls.append(name)
        return json.dumps([{"id": MID, "labelIds": ["INBOX"]}])

    async def go():
        return [e async for e in run_agent(
            meter=PassMeter(), adapter=adapter, choice=choice, purpose="triage", system="系統",
            messages=[Message.user("整理這封信")], gate=Gate(RULES, endpoint_specs(), record=record),
            allowed=TRIAGE_TOOLS, caller=caller, limits=limits, run_id="r1", now=lambda: NOW)]

    events = asyncio.run(go())
    return events, adapter, records, calls


def test_tool_then_answer():
    events, adapter, records, calls = run([
        reply(call("get_email", {"message_id": MID})),
        reply(TextBlock(text="這封是帳單"), stop="end_turn"),
    ])
    done = events[-1]
    assert isinstance(done, RunDone) and (done.stop, done.steps, done.text) == ("done", 2, "這封是帳單")
    assert [type(e) for e in events if isinstance(e, (StepStart, ToolDone))] == [StepStart, ToolDone, StepStart]
    assert calls == ["get_email"] and records[0].run_id == "r1"
    assert set(adapter.seen[0][1]) == TRIAGE_TOOLS  # 只給白名單工具
    assert [n for n, _ in adapter.seen] == [1, 3]
    assert done.cost_usd == 2 * cost_usd("anthropic", HAIKU.model, USAGE, NOW)


def test_denied_and_bad_json_go_back_to_model_and_loop_continues():
    events, _, records, calls = run([
        reply(call("archive", {"message_id": MID}, 0), call("get_email", {INVALID_ARGUMENTS_KEY: "{bad"}, 1)),
        reply(TextBlock(text="好"), stop="end_turn"),
    ])
    assert [r.status for r in records] == ["denied", "invalid"]
    assert calls == [] and events[-1].stop == "done"
    assert all(e.result.is_error for e in events if isinstance(e, ToolDone))


def test_max_steps_stops_with_complete_conversation():
    events, adapter, _, calls = run([reply(call("get_email", {"message_id": MID}))], limits=Limits(3, Decimal("1")))
    done = events[-1]
    assert (done.stop, done.steps, len(calls)) == ("max_steps", 3, 3)
    validate_conversation(done.messages)  # 每個工具呼叫都有結果，可以接著跑
    assert done.messages[-1].role == "user"


def test_budget_stops_before_overspending():
    step = cost_usd("anthropic", HAIKU.model, USAGE, NOW)
    events, _, _, _ = run([reply(call("get_email", {"message_id": MID}))], limits=Limits(25, step * Decimal("2.5")))
    done = events[-1]
    # 花了 2 步後，再一步會到 3 倍 > 2.5 倍，先停
    assert (done.stop, done.steps, done.cost_usd) == ("budget", 2, 2 * step)
    assert done.cost_usd <= step * Decimal("2.5")


def test_unpriced_model_refused_before_calling():
    choice = ModelChoice(provider="anthropic", model="claude-unknown-9")
    events, adapter, _, _ = run([reply(TextBlock(text="x"), stop="end_turn")], choice=choice)
    assert events[-1].stop == "error" and "價格" in events[-1].error and adapter.seen == []


def test_max_tokens_reported():
    events, _, _, _ = run([reply(TextBlock(text="寫到一半"), stop="max_tokens")])
    assert events[-1].stop == "max_tokens"


def test_sensitive_history_stops_before_cloud_request():
    adapter = ScriptedAdapter([reply(TextBlock(text="不應呼叫"), stop="end_turn")])

    async def go():
        return [e async for e in run_agent(
            meter=PassMeter(), adapter=adapter, choice=HAIKU, purpose="chat", system="系統",
            messages=[Message.user("請整理我的薪資明細")],
            gate=Gate(RULES, endpoint_specs(), record=lambda _: asyncio.sleep(0)),
            allowed=TRIAGE_TOOLS, caller=lambda *_: None, now=lambda: NOW,
            outbound_guard=lambda items: sensitive_text_reason(str([m.model_dump() for m in items])) is None)]

    events = asyncio.run(go())
    assert events[-1].stop == "sensitive" and adapter.seen == []


def test_sensitive_tool_result_stops_before_second_cloud_request():
    adapter = ScriptedAdapter([reply(call("get_email", {"message_id": MID}))])

    async def caller(name, args):
        return json.dumps([gmail(MID, sender="銀行 <a@esunbank.com.tw>", body="帳戶明細")])

    async def go():
        return [e async for e in run_agent(
            meter=PassMeter(), adapter=adapter, choice=HAIKU, purpose="chat", system="系統",
            messages=[Message.user("幫我查信")],
            gate=Gate(RULES, endpoint_specs(), record=lambda _: asyncio.sleep(0)),
            allowed=TRIAGE_TOOLS, caller=caller, now=lambda: NOW,
            outbound_guard=lambda items: sensitive_text_reason(str([m.model_dump() for m in items])) is None)]

    events = asyncio.run(go())
    assert events[-1].stop == "sensitive" and len(adapter.seen) == 1
    assert any(isinstance(e, ToolDone) for e in events)
