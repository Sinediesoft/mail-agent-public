"""模型模式與備援（企劃書 §08、決策 #19、#23、#24）。

resolve() 是純函式：給模式、用途與目前可用的模型（選單上 selectable 的項目），回傳要用哪個模型。
模式設定先寫在程式；P4 設定頁改從 model_modes 表載入，傳進 resolve 的 modes 參數即可。
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping

from pydantic import BaseModel, ConfigDict

from agent.providers.anthropic_adapter import AnthropicAdapter
from agent.providers.base import Adapter
from agent.providers.keys import provider_keys
from agent.providers.messages import Effort
from agent.providers.openai_compat_adapter import (
    GEMINI_BASE_URL,
    OLLAMA_BASE_URL,
    OpenAICompatAdapter,
)
from agent.providers.registry import MenuItem
from agent.providers.usage import Purpose

Mode = str  # "fast"｜"balanced"｜"deep"｜"local"｜"auto"，P4 可能讓使用者新增模式，不寫死成 Literal
ModelKey = tuple[str, str]  # (provider, model_id)


class ModeSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    label: str
    candidates: tuple[ModelKey, ...]  # 依序備援，略過不可用的
    effort: Effort | None = None
    fallback: Mode | None = None  # 候選都不可用時改用的模式


class ModelChoice(BaseModel):
    model_config = ConfigDict(frozen=True)

    provider: str
    model: str
    effort: Effort | None = None
    mode: Mode | None = None  # 指定模型時為 None


class NoModelAvailable(RuntimeError):
    pass


DEFAULT_MODES: dict[Mode, ModeSpec] = {
    "fast": ModeSpec(label="⚡ 快速", effort="low", candidates=(
        ("anthropic", "claude-haiku-5-5"), ("gemini", "gemini-3.5-flash-lite"),
    )),
    "balanced": ModeSpec(label="⚖️ 平衡", effort="medium", candidates=(
        ("anthropic", "claude-sonnet-5-5"), ("gemini", "gemini-3.8-flash"),
    )),
    "deep": ModeSpec(label="🧠 深度", effort="xhigh", fallback="balanced", candidates=(
        ("anthropic", "claude-opus-5-5"),
    )),
    # 本地模式沒有 fallback：Ollama 不能用時寧可失敗，也不把資料送上雲端
    "local": ModeSpec(label="🔒 本地", candidates=(
        ("ollama", "qwen3:4b-thinking-2507-q4_K_M"), ("ollama", "qwen3-vl:8b-thinking"),
    )),
}
DEFAULT_MODE: Mode = "balanced"

# 自動模式（企劃書 §08）：判讀→快速、對話→平衡、大型任務規劃→深度；背景任務也照這張表，不跟前端選的模式
AUTO_BY_PURPOSE: dict[Purpose, Mode] = {
    "triage": "fast",
    "chat": "balanced",
    "draft": "balanced",
    "digest": "balanced",
    "planning": "deep",
    "memory": "fast",  # 情節摘要（P6-5，#96）；整段對話只用本地時改走本地模式
    "eval": "balanced",
    "dev": "fast",
}


def available_models(menu: Iterable[MenuItem]) -> set[ModelKey]:
    return {(i.provider, i.model_id) for i in menu if i.selectable}


def resolve(
    mode: Mode,
    purpose: Purpose,
    available: set[ModelKey],
    *,
    sensitive: bool = False,
    modes: Mapping[Mode, ModeSpec] = DEFAULT_MODES,
) -> ModelChoice:
    """敏感內容一律走本地模式，不論選了哪個模式。"""
    if sensitive:
        mode = "local"
    elif mode == "auto":
        mode = AUTO_BY_PURPOSE[purpose]

    tried: list[Mode] = []
    while mode is not None and mode not in tried:
        tried.append(mode)
        spec = modes[mode]
        for provider, model in spec.candidates:
            if (provider, model) in available:
                return ModelChoice(provider=provider, model=model, effort=spec.effort, mode=mode)
        mode = spec.fallback
    raise NoModelAvailable(f"沒有可用的模型（試過 {'→'.join(tried)}）")


def build_adapters(keys: Mapping[str, str] | None = None) -> dict[str, Adapter]:
    """依金鑰建立各家 Adapter（預設重讀 secrets.env）；沒有金鑰的供應商不建（偵測時也會是 not_configured）。"""
    keys = provider_keys() if keys is None else keys
    adapters: dict[str, Adapter] = {"ollama": OpenAICompatAdapter(
        "ollama", os.environ.get("OLLAMA_BASE_URL", OLLAMA_BASE_URL), None)}
    if key := keys.get("anthropic"):
        adapters["anthropic"] = AnthropicAdapter(key)
    if key := keys.get("gemini"):
        adapters["gemini"] = OpenAICompatAdapter("gemini", GEMINI_BASE_URL, key)
    return adapters
