"""手動維護的模型目錄（決策 #21）：選單上的雲端模型、價格，以及列表 API 查不到的能力。

價格是標準價，每百萬 token、美元，2026-12-05 查官方價格頁：
- https://platform.claude.com/docs/en/about-claude/pricing
- https://aistudio.google.com/docs/pricing
價格有生效日期與分級（決策 #22）；漲價時加一筆新的 Price，不要改舊的，舊紀錄的費用才算得回來。
Ollama 模型不用登記：支援工具呼叫的會自動出現在選單，費用一律 0。
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from pydantic import BaseModel, ConfigDict

from agent.providers.discovery import ProviderName


class Price(BaseModel):
    model_config = ConfigDict(frozen=True)

    since: date = date.min
    # 分級：單次請求的輸入（含快取讀寫）不超過這個數才適用；None＝不分級或最高級
    max_prompt_tokens: int | None = None
    input: Decimal
    output: Decimal  # 含思考
    cache_read: Decimal
    cache_write: Decimal  # Anthropic 5 分鐘快取寫入；Gemini 隱式快取不收寫入費，填輸入價


class CatalogEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    provider: ProviderName
    model_id: str
    label: str
    prices: tuple[Price, ...]
    # 列表 API 查不到時才填（Gemini 不回傳工具與圖片能力）
    tools: bool | None = None
    vision: bool | None = None

    def price_for(self, prompt_tokens: int, day: date) -> Price:
        """day 當天、這個輸入長度適用的價格。"""
        since = max(p.since for p in self.prices if p.since <= day)
        tiers = [p for p in self.prices if p.since == since]
        tiers.sort(key=lambda p: p.max_prompt_tokens if p.max_prompt_tokens is not None else float("inf"))
        return next(p for p in tiers if p.max_prompt_tokens is None or prompt_tokens <= p.max_prompt_tokens)


def _p(input: str, output: str, cache_read: str, cache_write: str, **kw) -> Price:
    return Price(input=Decimal(input), output=Decimal(output), cache_read=Decimal(cache_read),
                 cache_write=Decimal(cache_write), **kw)


CATALOG: tuple[CatalogEntry, ...] = (
    CatalogEntry(provider="anthropic", model_id="claude-haiku-5-5", label="Claude Haiku 5.5", prices=(
        _p("0.10", "0.50", "0.01", "0.125", max_prompt_tokens=100_000),
        _p("0.50", "2.50", "0.05", "0.625"),  # 單次輸入超過 100K token，整次用高價
    )),
    CatalogEntry(provider="anthropic", model_id="claude-sonnet-5-5", label="Claude Sonnet 5.5", prices=(
        _p("2", "10", "0.10", "2.50"),
    )),
    CatalogEntry(provider="anthropic", model_id="claude-opus-5-5", label="Claude Opus 5.5", prices=(
        _p("4", "20", "0.20", "5"),
    )),
    CatalogEntry(provider="gemini", model_id="gemini-3.5-flash-lite", label="Gemini 3.5 Flash-Lite", tools=True,
                 vision=True, prices=(
        _p("0.30", "2.50", "0.03", "0.30"),
    )),
    CatalogEntry(provider="gemini", model_id="gemini-3.8-flash", label="Gemini 3.8 Flash", tools=True, vision=True,
                 prices=(
        _p("0.75", "3.75", "0.075", "0.75"),
        _p("1.50", "7.50", "0.15", "1.50", since=date(2027, 1, 1)),
    )),
)

CATALOG_BY_MODEL = {(e.provider, e.model_id): e for e in CATALOG}
