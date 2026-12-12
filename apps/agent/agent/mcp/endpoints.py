"""連到 n8n 的 MCP 端點（企劃書 §04 介面二）。

每組端點各用不同的 Bearer token：mail-tools 給 Agent（經權限閘過濾），
action-tools 只給核准執行器寄信，notify-tools 只給 LINE 對話與通知。
"""

from __future__ import annotations

import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

from agent.core.gate import spec_from_mcp
from agent.core.secrets import require_secret
from agent.providers.messages import ToolSpec


class McpToolError(RuntimeError):
    """n8n 回報工具執行失敗（例如 Gmail API 回 404）。"""


@dataclass(frozen=True)
class Endpoint:
    url_env: str
    default_url: str
    token_env: str

    def client(self) -> Client:
        url = os.environ.get(self.url_env, self.default_url)
        token = require_secret(self.token_env)
        http = httpx2.AsyncClient(headers={"Authorization": f"Bearer {token}"}, timeout=httpx2.Timeout(30, read=120))
        return Client(streamable_http_client(url, http_client=http), raise_exceptions=True)


MAIL_TOOLS = Endpoint("N8N_MAIL_TOOLS_URL", "http://127.0.0.1:5678/mcp/mail-tools", "N8N_MCP_MAIL_TOKEN")
ACTION_TOOLS = Endpoint("N8N_ACTION_TOOLS_URL", "http://127.0.0.1:5678/mcp/action-tools", "N8N_MCP_ACTION_TOKEN")
NOTIFY_TOOLS = Endpoint("N8N_NOTIFY_TOOLS_URL", "http://127.0.0.1:5678/mcp/notify-tools", "N8N_MCP_NOTIFY_TOKEN")


async def call_text(client: Client, name: str, arguments: dict[str, Any]) -> str:
    """呼叫工具並回傳文字結果；n8n 回報錯誤時丟 McpToolError。"""
    result = await client.call_tool(name, arguments)
    text = "\n".join(getattr(block, "text", "") for block in result.content)
    if result.is_error:
        raise McpToolError(text)
    return text


async def list_specs(client: Client) -> list[ToolSpec]:
    """端點上的工具清單，轉成模型看得懂的 ToolSpec（還沒經過權限閘）。"""
    result = await client.list_tools()
    return [spec_from_mcp(t.name, t.description, t.input_schema) for t in result.tools]


def caller_for(client: Client) -> Callable[[str, dict[str, Any]], Awaitable[str]]:
    async def call(name: str, arguments: dict[str, Any]) -> str:
        return await call_text(client, name, arguments)

    return call
