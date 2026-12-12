"""供應商偵測：呼叫各家「列出模型」API，成功＝已連線，並把回應解析成 ModelInfo（企劃書 §08）。

解析是純函式（用 .explore 存下的真實回應測），網路呼叫集中在 check_provider。
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Mapping
from typing import Any, Literal

import httpx2
from pydantic import BaseModel, ConfigDict

ProviderName = Literal["anthropic", "gemini", "ollama"]
ProviderStatus = Literal["connected", "error", "not_configured"]
PROVIDERS: tuple[ProviderName, ...] = ("anthropic", "gemini", "ollama")

ANTHROPIC_MODELS_URL = "https://api.anthropic.com/v1/models"
GEMINI_MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models"  # 原生端點才有上下文上限
OLLAMA_TAGS_URL = "http://127.0.0.1:11434/api/tags"
# 要和 `ollama serve` 的 OLLAMA_CONTEXT_LENGTH 一致；模型本身支援更長，但伺服器只開這麼大
OLLAMA_NUM_CTX = 16384

# Gemini 列表混著語音、圖片生成、嵌入、Live 等模型，名稱含這些字的不是一般對話模型（決策 #21）
_GEMINI_NOT_CHAT = (
    "tts", "image", "banana", "lyria", "transcribe", "robotics", "computer-use",
    "deep-research", "antigravity", "embedding", "live", "aqa", "genie",
)


class ModelInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    provider: ProviderName
    model_id: str
    display_name: str
    context_window: int | None = None  # 實際可用的輸入上限
    max_output: int | None = None
    # None＝列表 API 查不到，由模型目錄補
    tools: bool | None = None
    vision: bool | None = None
    thinking: bool | None = None
    raw: dict[str, Any]


class ProviderCheck(BaseModel):
    model_config = ConfigDict(frozen=True)

    provider: ProviderName
    status: ProviderStatus
    error: str | None = None
    models: tuple[ModelInfo, ...] = ()


# ---- 解析（純函式） ----

def parse_anthropic(items: list[dict[str, Any]]) -> list[ModelInfo]:
    def supported(m: dict[str, Any], key: str) -> bool | None:
        cap = (m.get("capabilities") or {}).get(key)
        return cap.get("supported") if cap else None

    return [
        ModelInfo(
            provider="anthropic",
            model_id=m["id"],
            display_name=m.get("display_name") or m["id"],
            context_window=m.get("max_input_tokens"),
            max_output=m.get("max_tokens"),
            tools=True,  # Claude 模型都支援工具呼叫，列表 API 沒有這個欄位
            vision=supported(m, "image_input"),
            thinking=supported(m, "thinking"),
            raw=m,
        )
        for m in items
    ]


def parse_gemini(items: list[dict[str, Any]]) -> list[ModelInfo]:
    out = []
    for m in items:
        model_id = m["name"].removeprefix("models/")
        if "generateContent" not in m.get("supportedGenerationMethods", []):
            continue
        if any(word in model_id for word in _GEMINI_NOT_CHAT):
            continue
        out.append(
            ModelInfo(
                provider="gemini",
                model_id=model_id,
                display_name=m.get("displayName") or model_id,
                context_window=m.get("inputTokenLimit"),
                max_output=m.get("outputTokenLimit"),
                thinking=m.get("thinking"),
                raw=m,
            )
        )
    return out


def parse_ollama(body: dict[str, Any], num_ctx: int = OLLAMA_NUM_CTX) -> list[ModelInfo]:
    out = []
    for m in body.get("models", []):
        caps = m.get("capabilities") or []
        if "completion" not in caps:  # 嵌入模型
            continue
        model_ctx = (m.get("details") or {}).get("context_length")
        out.append(
            ModelInfo(
                provider="ollama",
                model_id=m["name"],
                display_name=m["name"],
                context_window=min(model_ctx, num_ctx) if model_ctx else num_ctx,
                max_output=None,  # Ollama 的輸出上限就是剩下的上下文
                tools="tools" in caps,
                vision="vision" in caps,
                thinking="thinking" in caps,
                raw=m,
            )
        )
    return out


# ---- 呼叫 API ----

async def _get_json(client: httpx2.AsyncClient, url: str, **kwargs: Any) -> dict[str, Any]:
    r = await client.get(url, **kwargs)
    r.raise_for_status()
    return r.json()


async def _list_anthropic(client: httpx2.AsyncClient, key: str) -> list[ModelInfo]:
    headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
    items: list[dict[str, Any]] = []
    params: dict[str, Any] = {"limit": 1000}
    while True:
        page = await _get_json(client, ANTHROPIC_MODELS_URL, headers=headers, params=params)
        items += page["data"]
        if not page.get("has_more"):
            return parse_anthropic(items)
        params["after_id"] = page["last_id"]


async def _list_gemini(client: httpx2.AsyncClient, key: str) -> list[ModelInfo]:
    headers = {"x-goog-api-key": key}  # 金鑰放標頭，不放網址
    items: list[dict[str, Any]] = []
    params: dict[str, Any] = {"pageSize": 1000}
    while True:
        page = await _get_json(client, GEMINI_MODELS_URL, headers=headers, params=params)
        items += page.get("models", [])
        if not page.get("nextPageToken"):
            return parse_gemini(items)
        params["pageToken"] = page["nextPageToken"]


async def _list_ollama(client: httpx2.AsyncClient, _key: str) -> list[ModelInfo]:
    return parse_ollama(await _get_json(client, os.environ.get("OLLAMA_TAGS_URL", OLLAMA_TAGS_URL)))


_LISTERS = {"anthropic": _list_anthropic, "gemini": _list_gemini, "ollama": _list_ollama}
NEEDS_KEY = frozenset({"anthropic", "gemini"})


def _describe(exc: Exception) -> str:
    if isinstance(exc, httpx2.HTTPStatusError):
        status = exc.response.status_code
        hint = {401: "金鑰無效", 403: "沒有權限", 402: "額度用盡", 429: "額度用盡或超過速率限制"}.get(status, "")
        return f"HTTP {status} {hint}".strip()
    if isinstance(exc, httpx2.TransportError):
        return f"連線失敗：{type(exc).__name__}"
    return f"{type(exc).__name__}: {exc}"


async def check_provider(client: httpx2.AsyncClient, provider: ProviderName, key: str = "") -> ProviderCheck:
    if provider in NEEDS_KEY and not key:
        return ProviderCheck(provider=provider, status="not_configured")
    try:
        models = await _LISTERS[provider](client, key)
    except (httpx2.HTTPError, KeyError, ValueError) as exc:
        return ProviderCheck(provider=provider, status="error", error=_describe(exc))
    return ProviderCheck(provider=provider, status="connected", models=tuple(models))


async def check_all(keys: Mapping[str, str]) -> list[ProviderCheck]:
    async with httpx2.AsyncClient(timeout=20) as client:
        return list(await asyncio.gather(*(check_provider(client, p, keys.get(p, "")) for p in PROVIDERS)))
