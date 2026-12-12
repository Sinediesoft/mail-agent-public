"""工具權限閘（企劃書 §05、決策 #31）。

模型要呼叫工具時依序檢查：
1. 這次執行的用途白名單裡有沒有這個工具（模組依用途登記）
2. 工具有沒有登記等級；沒登記的一律不給模型、也不能呼叫
3. 參數檢查（由登記工具的模組提供）
4. 依等級處理：讀取直接執行；可逆寫入預設直接執行（設定成 ask 時不執行，等 P7 的核准流程）；
   需核准一律不在這裡執行，只能變成核准請求（P7）
每次呼叫（包括被擋下的）都寫一筆 tool_calls 紀錄。
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

from agent.core.untrusted import wrap_tool_result
from agent.providers.messages import INVALID_ARGUMENTS_KEY, TextBlock, ToolCallBlock, ToolResultBlock, ToolSpec


class Level(StrEnum):
    READ = "read"
    REVERSIBLE = "reversible"
    APPROVAL = "approval"


class InvalidArguments(ValueError):
    """參數檢查失敗；訊息會原樣回給模型，讓它修正後重試。"""


@dataclass(frozen=True)
class ToolRule:
    name: str
    level: Level
    validate: Callable[[Mapping[str, Any]], None] | None = None
    format: Callable[[str], str] | None = None  # 原始結果 → 給模型看的文字
    schema_patch: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)  # 補強端點給的參數 schema


Status = Literal["ok", "denied", "invalid", "error", "needs_approval"]


@dataclass(frozen=True)
class ToolCallRecord:
    run_id: str | None
    purpose: str
    tool: str
    level: Level | None
    arguments: Mapping[str, Any]
    status: Status
    error: str | None
    result_chars: int
    latency_ms: int


ToolCaller = Callable[[str, dict[str, Any]], Awaitable[str]]  # 呼叫 MCP 工具；失敗時丟例外
Recorder = Callable[[ToolCallRecord], Awaitable[None]]


def spec_from_mcp(name: str, description: str | None, schema: Mapping[str, Any]) -> ToolSpec:
    params = {k: v for k, v in schema.items() if k != "$schema"}
    params.setdefault("type", "object")
    return ToolSpec(name=name, description=description or "", parameters=params)


class Gate:
    def __init__(
        self,
        rules: Iterable[ToolRule],
        endpoint_tools: Iterable[ToolSpec],
        *,
        record: Recorder,
        reversible_mode: Literal["auto", "ask"] = "auto",
    ) -> None:
        self._rules = {r.name: r for r in rules}
        self._specs = {t.name: self._patched(t) for t in endpoint_tools if t.name in self._rules}
        self.unregistered = sorted({t.name for t in endpoint_tools} - set(self._rules))
        self._record = record
        self._reversible_mode = reversible_mode

    def with_local(self, rules: Iterable[ToolRule], specs: Iterable[ToolSpec]) -> Gate:
        """加上不在 MCP 端點上、由呼叫端自己執行的工具（例如工作筆記）；權限檢查與紀錄照舊。"""
        gate = Gate([*self._rules.values(), *rules], [], record=self._record, reversible_mode=self._reversible_mode)
        gate._specs = {**self._specs, **{s.name: gate._patched(s) for s in specs}}
        gate.unregistered = self.unregistered
        return gate

    def _patched(self, spec: ToolSpec) -> ToolSpec:
        patch = self._rules[spec.name].schema_patch
        if not patch:
            return spec
        props = {**spec.parameters.get("properties", {})}
        for key, extra in patch.items():
            props[key] = {**props.get(key, {}), **extra}
        return spec.model_copy(update={"parameters": {**spec.parameters, "properties": props}})

    def tools_for(self, allowed: Collection[str]) -> list[ToolSpec]:
        """這次執行給模型看的工具：已登記、端點上有、而且在用途白名單裡。"""
        return [spec for name, spec in self._specs.items() if name in allowed]

    async def run(
        self,
        call: ToolCallBlock,
        *,
        allowed: Collection[str],
        caller: ToolCaller,
        purpose: str,
        run_id: str | None = None,
        raw: bool = False,
    ) -> ToolResultBlock:
        """raw=True 給固定流程用（例如自動判讀自己解析 JSON）：成功時回原始結果，不整理、不加不可信標記。"""
        start = time.monotonic()
        rule = self._rules.get(call.name)
        level = rule.level if rule else None

        async def done(status: Status, text: str, error: str | None = None, chars: int = 0) -> ToolResultBlock:
            await self._record(ToolCallRecord(
                run_id=run_id, purpose=purpose, tool=call.name, level=level, arguments=call.arguments,
                status=status, error=error, result_chars=chars,
                latency_ms=round((time.monotonic() - start) * 1000),
            ))
            return ToolResultBlock(call_id=call.id, content=[TextBlock(text=text)], is_error=status != "ok")

        if rule is None or call.name not in self._specs or call.name not in allowed:
            return await done("denied", f"這次工作不能使用工具 {call.name}。", "不在白名單或未登記")
        if INVALID_ARGUMENTS_KEY in call.arguments:
            return await done("invalid", "參數不是合法的 JSON 物件，請重新產生完整參數。", "參數 JSON 解析失敗")
        if rule.validate is not None:
            try:
                rule.validate(call.arguments)
            except InvalidArguments as exc:
                return await done("invalid", f"參數不符：{exc}", str(exc))
        if rule.level is Level.APPROVAL or (rule.level is Level.REVERSIBLE and self._reversible_mode == "ask"):
            return await done("needs_approval", f"{call.name} 需要你本人核准，這次沒有執行。", "需要核准")

        try:
            result = await caller(call.name, dict(call.arguments))
        except Exception as exc:  # noqa: BLE001 — 端點錯誤回給模型，不讓整個執行中斷
            message = str(exc).strip() or type(exc).__name__
            return await done("error", f"工具執行失敗：{wrap_tool_result(call.name, message, 1000)}", message[:2000])
        if raw:
            return await done("ok", result, chars=len(result))
        text = rule.format(result) if rule.format else wrap_tool_result(call.name, result)
        return await done("ok", text, chars=len(result))
