"""呼叫 n8n 的 notify-tools MCP 端點（決策 #131）：LINE 推播與回覆，收件人固定為擁有者。

只有 LINE 對話與通知可以用這裡的函式；這些工具永遠不交給 LLM。
LINE 的 token 只在 n8n，Python 端只持有呼叫 MCP 端點用的 Bearer token。
"""

from __future__ import annotations

from typing import Any

from agent.mcp.endpoints import NOTIFY_TOOLS, McpToolError, call_text

Messages = list[dict[str, Any]]


def _check(messages: Messages) -> None:
    if not 1 <= len(messages) <= 5:
        raise ValueError("LINE 一次送 1～5 則訊息")


async def _call(name: str, arguments: dict[str, Any]) -> str:
    # 在 client 裡丟出的例外會被 MCP SDK 的 TaskGroup 包成 ExceptionGroup，先接住、離開後再丟
    async with NOTIFY_TOOLS.client() as client:
        try:
            return await call_text(client, name, arguments)
        except McpToolError as exc:
            error = exc
    raise error


async def list_notify_tools() -> list[str]:
    async with NOTIFY_TOOLS.client() as client:
        return [tool.name for tool in (await client.list_tools()).tools]


async def line_push(messages: Messages) -> str:
    """推播給擁有者，計入每月額度；回傳 n8n 轉回的 LINE API 回應文字。"""
    _check(messages)
    return await _call("line_push", {"messages": messages})


async def line_reply(reply_token: str, messages: Messages) -> str:
    """用 webhook 事件的 reply token 回覆，不計額度；token 只能用一次。"""
    _check(messages)
    return await _call("line_reply", {"reply_token": reply_token, "messages": messages})
