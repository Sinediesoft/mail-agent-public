"""P5-1：上下文預算、token 粗估與校正、迴圈在超過預算前停下。"""

import asyncio
import json

from contextlib import asynccontextmanager


from agent.core import chat as chat_module
from agent.core.chat import ChatDeps, ChatService
from agent.core.context import (
    ContextBudget,
    SUMMARY_REQUEST,
    ClearEdit,
    CompactEdit,
    ContextGauge,
    apply_edit,
    budget_for,
    measure,
    plan_clear,
    plan_compact,
    summary_request,
    wrap_summary,
    rough_tokens,
    snapshot_ratio,
)
from agent.core.runs import RunHub
from agent.modules.mail.tools import CHAT_TOOLS
from agent.core.gate import Gate
from agent.core.loop import ContextEdited, ContextMeasured, RunDone, run_agent
from agent.modules.mail.tools import RULES, TRIAGE_TOOLS
from agent.providers.messages import (
    Message,
    ProviderData,
    StreamDone,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    Usage,
    validate_conversation,
)
from tests.test_chat import wait_done, with_db
from tests.test_gate import MID, endpoint_specs
from tests.test_loop import HAIKU, NOW, PassMeter, ScriptedAdapter, call, reply
from tests.test_triage import needs_db


def test_budget_takes_smallest_of_window_price_tier_and_cap():
    assert budget_for("anthropic", "claude-haiku-5-5", 1_000_000) == ContextBudget(100_000, 32_000)  # 計價分級
    assert budget_for("anthropic", "claude-sonnet-5-5", 1_000_000) == ContextBudget(200_000, 32_000)  # 200K 封頂
    assert budget_for("gemini", "gemini-3.5-flash-lite", 1_048_576).input_limit == 200_000
    # 本地：16K 輸入輸出共用，輸出保留一半
    assert budget_for("ollama", "qwen3:4b-thinking-2507-q4_K_M", 16_384) == ContextBudget(8_192, 8_192)
    # 登錄表沒有上下文資料時只用封頂
    assert budget_for("anthropic", "claude-opus-5-5", None) == ContextBudget(200_000, 32_000)


def test_rough_tokens_counts_cjk_per_char_and_ascii_per_four():
    assert rough_tokens("") == 0
    assert rough_tokens("你好，世界") == 5
    assert rough_tokens("abcdefgh") == 2
    assert rough_tokens("帳單 bill") == 2 + 2  # 「帳單」＋「 bill」5 個字元


def test_measure_splits_by_part():
    messages = [
        Message.user("查信"),
        Message(role="assistant", content=[
            ThinkingBlock(text="想一下", provider_data=ProviderData(provider="anthropic", data={})),
            call("get_email", {"message_id": "m1"}),
        ]),
        Message(role="user", content=[ToolResultBlock(call_id="toolu_0", content=[TextBlock(text="信件內容")])]),
        Message(role="assistant", content=[TextBlock(text="好")]),
    ]
    parts = measure("系統提示", (), messages)
    assert parts["system"] == 4 and parts["user"] == 2 and parts["assistant"] == 1
    assert parts["thinking"] == 3 and parts["tool_results"] == 4
    assert parts["tool_calls"] == rough_tokens("get_email") + rough_tokens(json.dumps({"message_id": "m1"}))


def test_gauge_uses_last_actual_plus_calibrated_new_messages():
    gauge = ContextGauge("系統", ())
    first = [Message.user("一" * 98)]
    assert gauge.estimate(first) == 100 + rough_tokens("[]")  # 還沒有實際值：全部粗估
    gauge.observe(first, 300)  # 實際是粗估的約 3 倍
    ratio = 300 / gauge_rough(first)
    later = [*first, Message(role="assistant", content=[TextBlock(text="二" * 50)])]
    assert gauge.estimate(later) == 300 + round(50 * ratio)


def gauge_rough(messages):
    return rough_tokens("系統") + rough_tokens("[]") + sum(
        v for k, v in measure("", (), messages).items() if k not in ("system", "tools"))


class BudgetAdapter(ScriptedAdapter):
    def __init__(self, responses):
        super().__init__(responses)
        self.max_tokens = []

    async def stream(self, *, max_tokens=1024, **kwargs):
        self.max_tokens.append(max_tokens)
        async for event in super().stream(max_tokens=max_tokens, **kwargs):
            yield event


def run(responses, budget):
    adapter = BudgetAdapter(responses)

    async def record(_):
        pass

    async def caller(name, args):
        return "信" * 3_000  # 每次讀信約 3,000 token

    async def go():
        return [e async for e in run_agent(
            meter=PassMeter(), adapter=adapter, choice=HAIKU, purpose="chat", system="系統",
            messages=[Message.user("整理信")], gate=Gate(RULES, endpoint_specs(), record=record),
            allowed=TRIAGE_TOOLS, caller=caller, budget=budget, run_id="r1", now=lambda: NOW)]

    return asyncio.run(go()), adapter


def test_loop_reports_estimate_and_actual_each_step():
    events, adapter = run([
        reply(call("get_email", {"message_id": MID}), usage=Usage(input_tokens=1_000, cache_read_tokens=500)),
        reply(TextBlock(text="好了"), stop="end_turn", usage=Usage(input_tokens=4_600)),
    ], ContextBudget(input_limit=100_000, max_tokens=4_000))
    measured = [e for e in events if isinstance(e, ContextMeasured)]
    assert [(m.step, m.actual, m.limit) for m in measured] == [(1, 1_500, 100_000), (2, 4_600, 100_000)]
    # 第二步的估計＝第一步實際值＋新加的工具呼叫與 3,000 字結果（依第一步的比例放大）
    assert measured[1].estimated > 1_500 + 3_000
    assert 3_000 <= measured[1].parts["tool_results"] < 3_100  # 結果外面還包了不可信標記
    assert adapter.max_tokens == [4_000, 4_000]  # 輸出保留取自預算
    assert events[-1].stop == "done"


def test_loop_stops_before_sending_over_budget():
    events, adapter = run([reply(call("get_email", {"message_id": MID}), usage=Usage(input_tokens=1_500))],
                          ContextBudget(input_limit=6_000, max_tokens=4_000))
    done = events[-1]
    assert isinstance(done, RunDone) and done.stop == "context" and "6,000" in done.error
    # 1,500 → +3,000×比例 → 下一次會超過，在呼叫模型之前就停；對話完整、可以接著跑
    # 清不了（沒有舊結果）、也沒有夠多的舊內容可壓 → 不呼叫模型，直接停
    assert len(adapter.max_tokens) == done.steps < 25
    validate_conversation(done.messages)


def test_gauge_ratio_is_clamped():
    gauge = ContextGauge("", ())
    first = [Message.user("一" * 10)]
    gauge.observe(first, 90_000)  # 測試假資料或大量看不到的思考：比例不能無限放大
    later = [*first, Message.user("二" * 100)]
    assert gauge.estimate(later) == 90_000 + 400


def test_gauge_starts_from_previous_ratio():
    first = [Message.user("一" * 98)]
    assert ContextGauge("系統", (), ratio=1.5).estimate(first) == round((100 + rough_tokens("[]")) * 1.5)
    assert snapshot_ratio(3_000, {"system": 1_000, "user": 1_000}) == 1.5
    assert snapshot_ratio(0, {"user": 10}) == 1.0 and snapshot_ratio(10**6, {"user": 1}) == 4.0



# ---- P5-2 清除舊工具結果 ----

def thinking(text="想"):
    return ThinkingBlock(text=text, provider_data=ProviderData(provider="anthropic", data={"signature": "s"}))


def result(i, text):
    return Message(role="user", content=[ToolResultBlock(call_id=f"toolu_{i}", content=[TextBlock(text=text)])])


def reading(n, size=1_000):
    """使用者問一句，模型讀 n 封信，每封 size 字。"""
    messages = [Message.user("整理")]
    for i in range(n):
        messages += [Message(role="assistant", content=[thinking(), call("get_email", {"message_id": f"m{i}"}, i)]),
                     result(i, "信" * size)]
    return messages


def test_apply_edit_replaces_results_and_drops_thinking_before_the_cut():
    messages = [*reading(2), Message(role="assistant", content=[thinking()])]
    edit = ClearEdit(cleared=(("toolu_0", "[移除了]"),), thinking_upto=6, freed_tokens=0)
    out = apply_edit(messages, edit)
    assert out[2].content[0].content == [TextBlock(text="[移除了]")]  # 用紀錄裡存的替代文字
    legacy = apply_edit(messages, ClearEdit(cleared=(("toolu_0", None),), thinking_upto=6, freed_tokens=0))
    assert 'get_email({"message_id": "m0"})' in legacy[2].content[0].content[0].text
    assert "當時有正常回傳" in legacy[2].content[0].content[0].text  # 講清楚是系統移除，不是工具失敗
    assert out[4].content == messages[4].content  # 沒被選到的照舊
    assert not any(isinstance(b, ThinkingBlock) for m in out for b in m.content)
    assert out[5].content == [TextBlock(text="（沒有內容）")]  # 只有思考的回覆被清空也不能是空訊息
    assert apply_edit(messages, edit) == out  # 每次重現都一樣
    validate_conversation(out[:5])


def test_plan_clear_waits_for_70_percent_then_clears_oldest_to_40():
    gauge = ContextGauge("", ())
    messages = reading(6)  # 六個結果各約 1,000 token
    assert plan_clear(messages, 6_900, 10_000, gauge) is None
    edit = plan_clear(messages, 7_100, 10_000, gauge)
    # 7,100 → 每清一封約少 980（扣掉替代文字），清四封才到 4,000 以下；第五封不用清
    assert [c for c, _ in edit.cleared] == ["toolu_0", "toolu_1", "toolu_2", "toolu_3"]
    assert edit.thinking_upto == len(messages) and "get_email" in edit.cleared[0][1]
    assert 7_100 - edit.freed_tokens <= 4_000
    # 清不到目標時能清的都清，但最後一則（模型還沒看過的結果）不能清
    most = plan_clear(messages, 9_900, 10_000, gauge)
    assert [c for c, _ in most.cleared] == [f"toolu_{i}" for i in range(5)]
    # 已經清過的不再算
    assert plan_clear(apply_edit(messages, most), 9_900, 10_000, gauge) is None


def test_plan_clear_never_touches_the_latest_results():
    messages = reading(1, size=9_000)
    assert plan_clear(messages, 9_500, 10_000, ContextGauge("", ())) is None


class RecordingAdapter(BudgetAdapter):
    def __init__(self, responses):
        super().__init__(responses)
        self.sent = []

    async def stream(self, *, messages, **kwargs):
        self.sent.append(list(messages))
        async for event in super().stream(messages=messages, **kwargs):
            yield event


class SummaryAdapter(RecordingAdapter):
    """摘要請求固定回 summary（空字串＝摘要失敗），不消耗腳本，也不算進 sent。"""

    def __init__(self, responses, summary=""):
        super().__init__(responses)
        self.summary, self.summaries = summary, 0

    async def stream(self, *, messages, **kwargs):
        last = messages[-1].content[-1]
        if isinstance(last, TextBlock) and last.text.startswith(SUMMARY_REQUEST[:20]):
            self.summaries += 1
            yield StreamDone(response=reply(TextBlock(text=self.summary), stop="end_turn", usage=Usage()))
            return
        async for event in super().stream(messages=messages, **kwargs):
            yield event


def reads(n, start=0):
    """模型依序讀 n 封信、最後回答；用量為 0，估計全靠粗估，比較好算。"""
    steps = [reply(thinking(), call("get_email", {"message_id": MID}, start + i), usage=Usage()) for i in range(n)]
    return [*steps, reply(TextBlock(text="整理好了"), stop="end_turn", usage=Usage())]


def test_loop_clears_when_summary_fails_and_keeps_going():
    adapter = SummaryAdapter(reads(6))  # 摘要失敗（決策 #56：壓縮不成才清除）

    async def record(_):
        pass

    async def caller(name, args):
        return "信" * 3_000

    gate = Gate(RULES, endpoint_specs(), record=record)
    fixed = ContextGauge("系統", gate.tools_for(TRIAGE_TOOLS)).estimate([])
    # 每封信約佔上限四分之一：讀到第三封超過 70%，清掉最舊兩封，之後兩步不必再清
    budget = ContextBudget(input_limit=fixed + 12_000, max_tokens=1_000)

    async def go():
        return [e async for e in run_agent(
            meter=PassMeter(), adapter=adapter, choice=HAIKU, purpose="chat", system="系統",
            messages=[Message.user("整理信")], gate=gate, allowed=TRIAGE_TOOLS, caller=caller,
            budget=budget, run_id="r1", now=lambda: NOW)]

    events = asyncio.run(go())
    edits = [e for e in events if isinstance(e, ContextEdited)]
    assert events[-1].stop == "done" and edits
    assert all(e.after < e.before for e in edits)
    first = edits[0]
    assert [c for c, _ in first.edit.cleared] == ["toolu_0", "toolu_1"]
    sent = adapter.sent[first.step - 1]  # 清除後送出的那一步
    cleared_ids = {c for c, _ in first.edit.cleared}
    for block in (b for m in sent for b in m.content):
        assert not isinstance(block, ThinkingBlock) or sent.index(next(
            m for m in sent if block in m.content)) >= first.edit.thinking_upto
        if isinstance(block, ToolResultBlock) and block.call_id in cleared_ids:
            assert "移除 get_email" in block.content[0].text
    # 下一次清除之前，每一步的前段都跟清除後那一步一模一樣（思考區塊綁定前文）
    end = edits[1].step - 1 if len(edits) > 1 else len(adapter.sent)
    assert end > first.step
    for later in adapter.sent[first.step:end]:
        assert later[:len(sent)] == sent
    for every in adapter.sent:
        validate_conversation(every)
    assert adapter.summaries >= 1


def test_loop_compacts_before_clearing_old_results():
    adapter = SummaryAdapter(reads(6), summary="## 已完成\n讀了前幾封信")

    async def record(_):
        pass

    async def caller(name, args):
        return "信" * 3_000

    gate = Gate(RULES, endpoint_specs(), record=record)
    fixed = ContextGauge("系統", gate.tools_for(TRIAGE_TOOLS)).estimate([])

    async def go():
        return [e async for e in run_agent(
            meter=PassMeter(), adapter=adapter, choice=HAIKU, purpose="chat", system="系統",
            messages=[Message.user("整理信")], gate=gate, allowed=TRIAGE_TOOLS, caller=caller,
            budget=ContextBudget(input_limit=fixed + 12_000, max_tokens=1_000), run_id="r1", now=lambda: NOW)]

    events = asyncio.run(go())
    edits = [e.edit for e in events if isinstance(e, ContextEdited)]
    assert events[-1].stop == "done" and edits
    assert all(isinstance(e, CompactEdit) for e in edits)  # 摘要成功就不清除工具結果
    first = next(i for i, m in enumerate(adapter.sent) if "讀了前幾封信" in m[0].content[0].text)
    assert all(not isinstance(b, ToolResultBlock) or "移除" not in b.content[0].text
               for m in adapter.sent[first] for b in m.content)


@needs_db
def test_chat_saves_edits_and_replays_same_prefix_next_turn(monkeypatch):
    async def test(maker):
        adapter = SummaryAdapter(reads(4))

        @asynccontextmanager
        async def tools():
            async def record(_):
                pass

            async def caller(name, args):
                return "信" * 3_000

            yield Gate(RULES, endpoint_specs(), record=record), caller

        async def avail():
            return {("anthropic", HAIKU.model)}

        gate = Gate(RULES, endpoint_specs(), record=None)
        fixed = ContextGauge("系統", gate.tools_for(CHAT_TOOLS)).estimate([])
        monkeypatch.setattr(chat_module, "budget_for",
                            lambda *a, **k: ContextBudget(input_limit=fixed + 8_000, max_tokens=1_000))
        deps = ChatDeps(sessionmaker=maker, meter=PassMeter(), adapters={"anthropic": adapter}, available=avail,
                        system="系統", allowed=CHAT_TOOLS, tools=tools, now=lambda: NOW)
        chat = ChatService(deps, RunHub(keep_seconds=60))
        c = await chat.create("fast")
        first = await chat.send(c["id"], "整理信")
        await wait_done(chat, first["run_id"])
        events = [e for e in chat.hub.get(first["run_id"]).events if e.type == "context_edit"]
        assert events and chat.hub.get(first["run_id"]).events[-1].data["stop"] == "done"
        last_sent = adapter.sent[-1]

        # 第二輪：從資料庫重建的歷史，套用清除紀錄後要跟上一輪最後送出的內容一模一樣（思考區塊才不會失效）
        adapter.responses = [reply(TextBlock(text="好"), stop="end_turn", usage=Usage())]
        second = await chat.send(c["id"], "謝謝")
        await wait_done(chat, second["run_id"])
        assert adapter.sent[-1][:len(last_sent)] == last_sent
        # 網頁看到的仍是原文
        got = await chat.get(c["id"])
        texts = [b.get("text", "") for m in got["messages"] for b in m["blocks"] if b["type"] == "tool_result"]
        assert texts and not any("系統為了節省上下文" in t for t in texts)
        # 上下文檢視器：每步大小、清除了哪些工具（附參數）
        ctx = await chat.context(c["id"])
        assert [s["step"] for s in ctx["steps"]][:2] == [1, 2] and all(s["limit"] for s in ctx["steps"])
        clear = ctx["edits"][0]
        assert clear["kind"] == "clear" and clear["before"] > clear["after"]
        assert clear["cleared"][0] == {"name": "get_email", "arguments": {"message_id": MID}}

    with_db(test)



# ---- P5-3 摘要壓縮 ----

def chat_turns(n, size=5_000):
    """n 輪純文字對話，每輪回答 size 字。"""
    out = []
    for i in range(n):
        out += [Message.user(f"問題{i}"),
                Message(role="assistant", content=[thinking(), TextBlock(text="答" * size)])]
    return out


def test_plan_compact_keeps_whole_turn_when_small_else_last_step():
    gauge = ContextGauge("", ())
    history = [*chat_turns(2), Message.user("新問題")]
    assert plan_compact(history, 10_000, gauge) == 4  # 從這一輪使用者的話開始留
    # 這一輪自己就很大：只留最近一步（最後一則模型回覆＋結果）
    big_turn = [*chat_turns(1), *reading(3, size=2_000)]
    assert plan_compact(big_turn, 10_000, gauge) == len(big_turn) - 2
    # 只有一則請求、還沒有任何回覆：沒東西可壓
    assert plan_compact([Message.user("信" * 9_000)], 10_000, gauge) is None
    # 要壓掉的不到摘要長度（1,000）的兩倍：壓了可能反而變大，不壓
    assert plan_compact([*chat_turns(2, size=500), Message.user("新問題")], 10_000, gauge) is None


def test_summary_request_reuses_prefix():
    history = reading(2)
    request = summary_request(history, 10_000)
    wanted = SUMMARY_REQUEST.format(chars=1_000)  # 摘要長度是上限的十分之一
    assert request[:-1] == history[:-1]  # 前文原樣（快取命中）
    assert request[-1].content[:-1] == history[-1].content and request[-1].content[-1].text == wanted
    after_reply = [*history, Message(role="assistant", content=[TextBlock(text="好")])]
    assert summary_request(after_reply, 10_000)[-1] == Message.user(wanted)
    assert "2000 字以內" in summary_request(history, 200_000)[-1].content[-1].text


def test_compact_edit_replaces_old_turns_and_strips_old_thinking():
    history = [*chat_turns(2), Message.user("新問題")]
    edit = CompactEdit(summary=wrap_summary("## 使用者目標\n整理信", history, 4), keep_from=4,
                       thinking_upto=len(history), freed_tokens=0)
    out = apply_edit(history, edit)
    assert len(out) == 1 and out[0].role == "user"
    assert out[0].content[0].text.startswith("<conversation_summary>") and out[0].content[1].text == "新問題"
    assert "這一輪使用者的要求" not in out[0].content[0].text  # 整輪都留著，不必另外附
    # 之後才加進來的回覆，思考區塊是對著壓縮後內容產生的，重現時要保留
    later = [*history, Message(role="assistant", content=[thinking("新的"), TextBlock(text="好")])]
    replay = apply_edit(later, edit)
    assert replay[:1] == out and isinstance(replay[1].content[0], ThinkingBlock)
    validate_conversation(replay)


def test_compact_mid_turn_keeps_last_step_and_quotes_request():
    turn = [Message.user("讀三封信"), *reading(3)[1:]]
    keep = len(turn) - 2
    edit = CompactEdit(summary=wrap_summary("已讀兩封", turn, keep), keep_from=keep, thinking_upto=len(turn),
                       freed_tokens=0)
    out = apply_edit(turn, edit)
    assert [m.role for m in out] == ["user", "assistant", "user"]
    assert "這一輪使用者的要求（原文）：\n讀三封信" in out[0].content[0].text
    assert not any(isinstance(b, ThinkingBlock) for m in out for b in m.content)
    validate_conversation(out)


def test_loop_compacts_long_history():
    summary = reply(TextBlock(text="## 使用者目標\n回答新問題"), stop="end_turn", usage=Usage())
    answer = reply(TextBlock(text="新答案"), stop="end_turn", usage=Usage())
    adapter = RecordingAdapter([summary, answer])

    async def record(_):
        pass

    async def caller(name, args):
        return ""

    gate = Gate(RULES, endpoint_specs(), record=record)
    fixed = ContextGauge("系統", gate.tools_for(TRIAGE_TOOLS)).estimate([])
    history = [*chat_turns(2), Message.user("新問題")]

    async def go():
        return [e async for e in run_agent(
            meter=PassMeter(), adapter=adapter, choice=HAIKU, purpose="chat", system="系統", messages=history,
            gate=gate, allowed=TRIAGE_TOOLS, caller=caller, budget=ContextBudget(fixed + 12_000, 1_000),
            run_id="r1", now=lambda: NOW)]

    events = asyncio.run(go())
    edits = [e for e in events if isinstance(e, ContextEdited)]
    assert len(edits) == 1 and isinstance(edits[0].edit, CompactEdit) and edits[0].edit.keep_from == 4
    assert adapter.sent[0][-1].content[-1].text.startswith(SUMMARY_REQUEST[:20])  # 先請同一個模型寫摘要
    assert len(adapter.sent[1]) == 1 and "回答新問題" in adapter.sent[1][0].content[0].text
    assert edits[0].after < edits[0].before and edits[0].edit.freed_tokens > 0
    assert events[-1].stop == "done" and events[-1].text == "新答案"


def test_loop_drops_summary_that_is_not_smaller():
    summary = reply(TextBlock(text="摘" * 30_000), stop="end_turn", usage=Usage())
    answer = reply(TextBlock(text="新答案"), stop="end_turn", usage=Usage())
    adapter = RecordingAdapter([summary, answer])

    async def record(_):
        pass

    async def caller(name, args):
        return ""

    gate = Gate(RULES, endpoint_specs(), record=record)
    fixed = ContextGauge("系統", gate.tools_for(TRIAGE_TOOLS)).estimate([])
    history = [*chat_turns(2), Message.user("新問題")]

    async def go():
        return [e async for e in run_agent(
            meter=PassMeter(), adapter=adapter, choice=HAIKU, purpose="chat", system="系統", messages=history,
            gate=gate, allowed=TRIAGE_TOOLS, caller=caller, budget=ContextBudget(fixed + 12_000, 1_000),
            run_id="r1", now=lambda: NOW)]

    events = asyncio.run(go())
    assert not any(isinstance(e, ContextEdited) for e in events)
    assert adapter.sent[1] == history and events[-1].stop == "done"  # 摘要沒用上，照原樣送出


@needs_db
def test_chat_saves_compaction_and_replays_same_prefix(monkeypatch):
    async def test(maker):
        long = reply(TextBlock(text="答" * 5_000), stop="end_turn", usage=Usage())
        adapter = RecordingAdapter([long])

        @asynccontextmanager
        async def tools():
            async def record(_):
                pass

            async def caller(name, args):
                return ""

            yield Gate(RULES, endpoint_specs(), record=record), caller

        async def avail():
            return {("anthropic", HAIKU.model)}

        fixed = ContextGauge("系統", Gate(RULES, endpoint_specs(), record=None).tools_for(CHAT_TOOLS)).estimate([])
        monkeypatch.setattr(chat_module, "budget_for",
                            lambda *a, **k: ContextBudget(input_limit=fixed + 12_000, max_tokens=1_000))
        deps = ChatDeps(sessionmaker=maker, meter=PassMeter(), adapters={"anthropic": adapter}, available=avail,
                        system="系統", allowed=CHAT_TOOLS, tools=tools, now=lambda: NOW)
        chat = ChatService(deps, RunHub(keep_seconds=60))
        c = await chat.create("fast")

        async def turn(text, responses):
            adapter.responses = list(responses)
            started = await chat.send(c["id"], text)
            await wait_done(chat, started["run_id"])
            return chat.hub.get(started["run_id"]).events

        await turn("一", [long])
        await turn("二", [long])
        events = await turn("三", [reply(TextBlock(text="## 已完成\n回答過一、二"), stop="end_turn", usage=Usage()),
                                   reply(TextBlock(text="好"), stop="end_turn", usage=Usage())])
        kinds = [e.data["kind"] for e in events if e.type == "context_edit"]
        assert kinds == ["compact"] and events[-1].data["stop"] == "done"
        last_sent = adapter.sent[-1]
        assert len(last_sent) == 1 and "回答過一、二" in last_sent[0].content[0].text

        await turn("四", [reply(TextBlock(text="好"), stop="end_turn", usage=Usage())])
        assert adapter.sent[-1][:len(last_sent)] == last_sent  # 從資料庫重建＋套用壓縮紀錄，前段一模一樣
        got = await chat.get(c["id"])
        assert len(got["messages"]) == 8  # 網頁仍有全部原文
        compact = (await chat.context(c["id"]))["edits"][0]
        assert compact["kind"] == "compact" and "回答過一、二" in compact["summary"] and compact["cleared"] == []

    with_db(test)


def test_loop_defers_calls_once_a_step_reads_a_quarter_of_the_budget():
    """決策 #60：一步裡的工具結果到輸入上限 25% 後，後面的呼叫不執行，請模型分批再讀。"""
    batch = reply(*(call("get_email", {"message_id": MID}, i) for i in range(5)), usage=Usage())
    adapter = RecordingAdapter([batch, reply(TextBlock(text="好"), stop="end_turn", usage=Usage())])
    read = []

    async def record(_):
        pass

    async def caller(name, args):
        read.append(args)
        return "信" * 3_000

    gate = Gate(RULES, endpoint_specs(), record=record)
    fixed = ContextGauge("系統", gate.tools_for(TRIAGE_TOOLS)).estimate([])

    async def go():
        return [e async for e in run_agent(
            meter=PassMeter(), adapter=adapter, choice=HAIKU, purpose="chat", system="系統",
            messages=[Message.user("整理信")], gate=gate, allowed=TRIAGE_TOOLS, caller=caller,
            budget=ContextBudget(input_limit=fixed + 20_000, max_tokens=1_000), run_id="r1", now=lambda: NOW)]

    events = asyncio.run(go())
    assert events[-1].stop == "done"
    assert len(read) == 2  # 第 2 封讀完已超過 5,000，第 3～5 封沒有執行
    results = adapter.sent[1][-1].content
    assert [r.call_id for r in results] == [f"toolu_{i}" for i in range(5)]
    assert ["系統分批" in r.content[0].text for r in results] == [False, False, True, True, True]
    validate_conversation(adapter.sent[1])
