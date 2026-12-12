"""Agent 迴圈（企劃書 §05、決策 #33、#34）。

一步＝一次模型呼叫：模型回工具呼叫 → 每個呼叫都經過權限閘 → 結果接回對話 → 下一步，
直到模型不再呼叫工具，或碰到步數／費用上限。上限只在呼叫模型「之前」檢查，
所以停下來時對話一定完整（每個工具呼叫都有結果），之後可以接著跑。

這裡是通用核心，不知道郵件模組：工具、用途白名單、系統提示都由呼叫端給。
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable, Collection
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from decimal import Decimal
from typing import Literal
from uuid import uuid4

from agent.core.context import (
    CLEAR_AT,
    STEP_RESULTS_SHARE,
    CompactEdit,
    ContextBudget,
    ContextEdit,
    ContextGauge,
    apply_edit,
    deferred_result,
    measure,
    plan_clear,
    plan_compact,
    prompt_tokens,
    result_tokens,
    summary_request,
    wrap_summary,
)
from agent.core.gate import Gate, ToolCaller
from agent.core.notes import Notebook
from agent.providers.base import Adapter, ProviderError
from agent.providers.messages import (
    Message,
    StreamDone,
    StreamEvent,
    ToolCallBlock,
    ToolResultBlock,
    Usage,
)
from agent.providers.routing import ModelChoice
from agent.providers.usage import Purpose, UsageMeter, cost_usd

# 工具結果整理完、交給模型前的附註（例如依寄件人附上長期記憶，決策 #83）
Annotate = Callable[[int, ToolCallBlock, ToolResultBlock], Awaitable[ToolResultBlock]]


@dataclass(frozen=True)
class Limits:
    max_steps: int
    max_cost_usd: Decimal


# 決策 #33：對話每次執行 25 步＋US$1（P4 改成設定）
CHAT_LIMITS = Limits(max_steps=25, max_cost_usd=Decimal("1"))

# context：估計下一步的輸入會超過上下文預算（決策 #52）
StopKind = Literal["done", "max_steps", "budget", "context", "max_tokens", "refusal", "error", "sensitive"]
_STOP: dict[str, StopKind] = {"max_tokens": "max_tokens", "refusal": "refusal"}


@dataclass(frozen=True)
class StepStart:
    step: int


@dataclass(frozen=True)
class ToolDone:
    call: ToolCallBlock
    result: ToolResultBlock


@dataclass(frozen=True)
class ContextMeasured:
    """一步送出的上下文：呼叫前的估計、供應商回報的實際值、各區塊粗估（P5-1）。"""

    step: int
    estimated: int
    actual: int
    limit: int | None
    parts: dict[str, int]


@dataclass(frozen=True)
class ContextEdited:
    """呼叫模型前清掉了舊工具結果（P5-2）或壓縮成摘要（P5-3）；呼叫端要存下來，之後的執行照樣重現。"""

    step: int  # 清除後要送出的是第幾步
    edit: ContextEdit
    before: int  # 清除前的估計
    after: int


@dataclass(frozen=True)
class Appended:
    """對話多了一則訊息（模型回覆，或一步的全部工具結果）；呼叫端可以邊跑邊存。"""

    message: Message


@dataclass(frozen=True)
class RunDone:
    run_id: str
    stop: StopKind
    steps: int
    cost_usd: Decimal
    messages: list[Message]
    error: str | None = None

    @property
    def text(self) -> str:
        """最後一則模型回覆的文字。"""
        last = next((m for m in reversed(self.messages) if m.role == "assistant"), None)
        return last.text if last else ""


LoopEvent = StreamEvent | StepStart | ToolDone | ContextMeasured | ContextEdited | Appended | RunDone


async def run_agent(
    *,
    meter: UsageMeter,
    adapter: Adapter,
    choice: ModelChoice,
    purpose: Purpose,
    system: str,
    messages: list[Message],
    gate: Gate,
    allowed: Collection[str],
    caller: ToolCaller,
    limits: Limits = CHAT_LIMITS,
    max_tokens: int = 8192,
    budget: ContextBudget | None = None,
    context_ratio: float = 1.0,
    notebook: Notebook | None = None,
    run_id: str | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
    annotate: Annotate | None = None,
    outbound_guard: Callable[[list[Message]], bool] | None = None,
) -> AsyncIterator[LoopEvent]:
    """跑一次執行，邊跑邊吐事件（串流文字、工具結果），最後一個事件一定是 RunDone。"""
    run_id = run_id or uuid4().hex
    messages = list(messages)
    tools = gate.tools_for(allowed) or None
    if budget:
        max_tokens = budget.max_tokens
    gauge = ContextGauge(system, tools or (), context_ratio)
    spent = last_step = Decimal(0)
    step = 0

    def finish(stop: StopKind, error: str | None = None) -> RunDone:
        return RunDone(run_id=run_id, stop=stop, steps=step, cost_usd=spent, messages=messages, error=error)

    if cost_usd(adapter.provider, choice.model, Usage(), now()) is None:
        yield finish("error", f"{choice.model} 沒有價格資料，無法控管費用，不執行")
        return

    while True:
        if outbound_guard is not None and not outbound_guard(messages):
            yield finish("sensitive", "這項工作含敏感內容，已暫停。可在 Gmail 手動處理。")
            return
        if step >= limits.max_steps:
            yield finish("max_steps")
            return
        # 下一步至少跟上一步一樣貴（對話只會變長），預估會超過就先停，不讓實際花費衝過上限
        if spent + last_step > limits.max_cost_usd:
            yield finish("budget")
            return

        # 決策 #56：超過 70% 先摘要壓縮；壓縮不適用、失敗或沒變小，才清除舊工具結果（P5-4 實測：
        # 先清除會讓模型丟掉還沒整理的內容、不信自己先前的回答；P5-6 有工作筆記時再試一次（#71、#72），
        # 一樣會讓模型不信自己的筆記、刪掉重讀，所以撤回，見 #73）
        estimated = gauge.estimate(messages)
        compacted = False
        if budget and estimated > budget.input_limit * CLEAR_AT:
            keep = plan_compact(messages, budget.input_limit, gauge)
            summary = None
            if keep is not None:
                summary, cost = await _summarize(meter, adapter, choice, purpose, system, messages, tools, budget, now)
                spent += cost
            if summary and keep is not None:
                # 決策 #67、#69：工作筆記的 key 清單附在摘要後面，跟著壓縮紀錄存，之後重現內容不變
                notes = notebook.for_summary() if notebook else ""
                compact = CompactEdit(summary=wrap_summary(summary, messages, keep) + notes, keep_from=keep,
                                      thinking_upto=len(messages), freed_tokens=0)
                shorter = apply_edit(messages, compact)
                after = gauge.estimate_fresh(shorter)
                if after < estimated:  # 摘要比被壓掉的還長就不用（費用照算）
                    messages, before, estimated, compacted = shorter, estimated, after, True
                    gauge.rebase()
                    compact = replace(compact, freed_tokens=before - after)
                    yield ContextEdited(step=step + 1, edit=compact, before=before, after=after)
        if budget and not compacted and (edit := plan_clear(messages, estimated, budget.input_limit, gauge)):
            messages = apply_edit(messages, edit)
            gauge.rebase()
            before, estimated = estimated, gauge.estimate(messages)
            yield ContextEdited(step=step + 1, edit=edit, before=before, after=estimated)
        if budget and estimated > budget.input_limit:
            yield finish("context", f"上下文估計 {estimated:,} token，超過這個模型的上限 {budget.input_limit:,}")
            return

        step += 1
        yield StepStart(step)
        response = None
        try:
            async for event in meter.stream(
                adapter, purpose=purpose, model=choice.model, effort=choice.effort,
                system=system, messages=messages, tools=tools, max_tokens=max_tokens,
            ):
                if isinstance(event, StreamDone):
                    response = event.response
                yield event
        except ProviderError as exc:
            yield finish("error", str(exc))
            return
        assert response is not None  # Adapter 保證最後一個事件是 StreamDone

        actual = prompt_tokens(response.usage)
        yield ContextMeasured(step=step, estimated=estimated, actual=actual,
                              limit=budget.input_limit if budget else None,
                              parts=dict(measure(system, tools or (), messages)))
        gauge.observe(messages, actual)

        last_step = cost_usd(adapter.provider, choice.model, response.usage, now()) or Decimal(0)
        spent += last_step
        messages.append(response.message)
        yield Appended(response.message)

        calls = response.message.tool_calls
        if not calls:
            yield finish(_STOP.get(response.stop_reason, "done"))
            return
        results = []
        room = budget.input_limit * STEP_RESULTS_SHARE if budget else None
        for call in calls:
            if room is not None and room <= 0:
                result = deferred_result(call)
            else:
                result = await gate.run(call, allowed=allowed, caller=caller, purpose=purpose, run_id=run_id)
                if annotate is not None and not result.is_error:
                    result = await annotate(step, call, result)
                if room is not None:
                    room -= result_tokens(result, gauge)
            results.append(result)
            yield ToolDone(call, result)
        messages.append(Message(role="user", content=results))
        yield Appended(messages[-1])


async def _summarize(
    meter: UsageMeter, adapter: Adapter, choice: ModelChoice, purpose: Purpose, system: str,
    messages: list[Message], tools: list | None, budget: ContextBudget, now: Callable[[], datetime],
) -> tuple[str | None, Decimal]:
    """請同一個模型對同一份前文寫摘要（決策 #54）；失敗或沒有文字就回 None，交給上限檢查。"""
    response = None
    try:
        async for event in meter.stream(
            adapter, purpose=purpose, model=choice.model, effort=choice.effort, system=system,
            messages=summary_request(messages, budget.input_limit), tools=tools, max_tokens=budget.max_tokens,
        ):
            if isinstance(event, StreamDone):
                response = event.response
    except ProviderError:
        return None, Decimal(0)
    if response is None:
        return None, Decimal(0)
    cost = cost_usd(adapter.provider, choice.model, response.usage, now()) or Decimal(0)
    text = response.message.text.strip()
    return (text or None), cost
