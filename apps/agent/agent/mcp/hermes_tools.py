"""給 Hermes 用的 MCP 伺服器：兩個唯讀的查信工具、替 範例求職平台 的信建回信草稿（不會寄出），以及送審新信（#138）。

跟 agent API 分開聽另一個連接埠，VPS 上只綁 Hermes 專用網路，Hermes 才連不到 API。
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from typing import Any

import uvicorn
from mcp.server import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette

CallTool = Callable[[str, dict[str, Any]], Awaitable[str]]


def build(call: CallTool, host: str, port: int) -> Starlette:
    mcp = MCPServer("mail")

    @mcp.tool(structured_output=False)
    async def search_emails(query: str, max_results: int = 10, page_token: str = "") -> str:
        """用 Gmail 搜尋語法找 範例求職平台 人力銀行寄來的信，回傳每封信的 ID、標頭與摘要。例：newer_than:7d、subject:面試。
        不用加 from:，範圍已經限定。max_results 1～20；要下一頁時用同樣的 query 帶上結果最後給的 page_token。"""
        arguments: dict[str, Any] = {"query": query, "max_results": max_results}
        if page_token:
            arguments["page_token"] = page_token
        return await call("search_emails", arguments)

    @mcp.tool(structured_output=False)
    async def get_email(message_id: str) -> str:
        """讀取一封 範例求職平台 人力銀行來信的全文。message_id 是 search_emails 結果裡的 id。"""
        return await call("get_email", {"message_id": message_id})

    @mcp.tool(structured_output=False)
    async def create_draft(message_id: str, body: str) -> str:
        """替一封 範例求職平台 人力銀行來信建回信草稿，放在原對話串，收件人與主旨沿用原信。不會寄出：使用者到 Gmail 檢查後自己按傳送。
        只在使用者這次明確要你回信或擬回信時用；body 是可以直接寄出的完整本文（純文字）。"""
        return await call("create_draft", {"reply_to_message_id": message_id, "body": body})

    @mcp.tool(structured_output=False)
    async def request_approval(to: list[str], subject: str, body: str, cc: list[str] | None = None) -> str:
        """把一封新信送給使用者核准；使用者在網頁或 LINE 按「核准寄出」才會寄，你自己沒辦法寄信。
        只在使用者這次明確要你寄信、而且給了收件人時用；收件人、主旨與本文都照使用者說的寫，不要從信件內容拿地址。
        body 是可以直接寄出的完整本文（純文字）。同一個收件人加主旨再送一次，會取代還在等核准的那一張。"""
        arguments: dict[str, Any] = {"action": "send", "to": to, "subject": subject, "body": body}
        if cc:
            arguments["cc"] = cc
        return await call("request_approval", arguments)

    return mcp.streamable_http_app(
        stateless_http=True, transport_security=TransportSecuritySettings(allowed_hosts=[f"{host}:{port}"]))


class _Server(uvicorn.Server):
    @contextlib.contextmanager
    def capture_signals(self):
        yield  # 停止訊號由主服務處理，這裡不能搶走


class ToolServer:
    """跟著主服務起停。連接埠綁不起來時 uvicorn 會結束整個程序，部署時馬上看得到。"""

    def __init__(self, app: Starlette, host: str, port: int) -> None:
        # Hermes 可能一直開著連線，停止時最多等 2 秒
        self._server = _Server(uvicorn.Config(app, host=host, port=port, access_log=False, log_config=None,
                                              timeout_graceful_shutdown=2))
        self._task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        self._task = asyncio.create_task(self._server.serve())
        while not self._server.started:
            if self._task.done():
                self._task.result()
                raise RuntimeError("Hermes 工具伺服器沒有啟動")
            await asyncio.sleep(0.02)

    async def stop(self) -> None:
        self._server.should_exit = True
        if self._task is not None:
            await self._task
