"""分類器介面（決策 #32）：自動判讀只依賴 `Classifier`，P3-6 可以換成 Jev 或「Jev 先判、低信心再交給 Haiku」。

`LlmClassifier`：依用途 triage 選模型（快速模式；敏感信一律本地，決策 #37）。
`HermesClassifier`：走 Hermes 的 Codex 訂閱（決策 #132），敏感信不送。
兩者都是一封信只呼叫一次，模型拿不到工具，只輸出 JSON。
"""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol

from agent.core.hermes import Completer
from agent.modules.mail.formatting import Email, render_email
from agent.modules.mail.procedural import Example, examples_block
from agent.modules.mail.prompts import CATEGORIES, OTHER, TRIAGE_SYSTEM
from agent.providers.base import Adapter
from agent.providers.messages import Message, ModelResponse, TextBlock
from agent.providers.routing import DEFAULT_MODES, ModelChoice, ModelKey, ModeSpec, resolve
from agent.providers.usage import Purpose, UsageMeter

VALID = frozenset(CATEGORIES) | {OTHER}
BODY_LIMIT = 3000  # 決策 #40
# Haiku 5.5 低 effort 仍會先短暫思考（P3-6 實測一封 205～283 token），300 會截斷
MAX_OUTPUT = 1024
# 本地思考型模型的思考也算在輸出裡（實測銀行對帳單分類思考 3,686 token），另給空間（對話長度 16K 內）；本地不花錢，只花時間
LOCAL_MAX_OUTPUT = 8000
SUMMARY_LIMIT = 60


class ClassifyError(RuntimeError):
    """模型沒有回出合法的分類（格式錯、分類不在清單、被截斷）。"""


@dataclass(frozen=True)
class Classification:
    category: str
    summary: str
    classifier: str
    provider: str | None = None
    model: str | None = None
    confidence: Decimal | None = None


class Classifier(Protocol):
    async def classify(self, email: Email, *, sensitive: bool, examples: Sequence[Example] = ()) -> Classification:
        """examples：使用者改過分類的相似信件（P6-4，#90），用不到的分類器可以忽略。"""
        ...


_JSON = re.compile(r"\{.*\}", re.DOTALL)


def parse_answer(text: str) -> tuple[str, str]:
    match = _JSON.search(text)
    if not match:
        raise ClassifyError(f"回應裡沒有 JSON：{text[:200]!r}")
    try:
        data = json.loads(match.group(0))
    except ValueError as exc:
        raise ClassifyError(f"JSON 格式錯誤：{match.group(0)[:200]!r}") from exc
    category = str(data.get("category", "")).strip().removeprefix("AI/")
    if category not in VALID:
        raise ClassifyError(f"分類不在清單裡：{category!r}")
    summary = " ".join(str(data.get("summary", "")).split())[:SUMMARY_LIMIT]
    return category, summary


def _answer(response: ModelResponse, limit: int | None) -> tuple[str, str]:
    if response.stop_reason == "max_tokens":
        raise ClassifyError(f"{response.model} 輸出被截斷" + (f"（上限 {limit} token）" if limit else ""))
    return parse_answer("".join(b.text for b in response.message.content if isinstance(b, TextBlock)))


def _prompt(email: Email, examples: Sequence[Example]) -> str:
    text = render_email(email, body_limit=BODY_LIMIT)
    return f"{examples_block(examples)}\n\n要分類的信：\n{text}" if examples else text


@dataclass
class LlmClassifier:
    meter: UsageMeter
    adapters: dict[str, Adapter]
    available: Callable[[], Awaitable[set[ModelKey]]]  # 每次判讀前讀模型登錄表，供應商掛掉時自動換備援
    purpose: Purpose = "triage"  # 評估用 "eval"，不算進每日判讀上限
    modes: Callable[[], Awaitable[Mapping[str, ModeSpec]]] | None = None  # 設定頁改過的模式；None＝程式預設

    async def classify(self, email: Email, *, sensitive: bool, examples: Sequence[Example] = ()) -> Classification:
        modes = await self.modes() if self.modes else DEFAULT_MODES
        choice: ModelChoice = resolve("auto", "triage", await self.available(), sensitive=sensitive, modes=modes)
        local = choice.provider == "ollama"
        response = await self.meter.complete(
            self.adapters[choice.provider], purpose=self.purpose, model=choice.model,
            system=TRIAGE_SYSTEM, messages=[Message.user(_prompt(email, examples))],
            max_tokens=LOCAL_MAX_OUTPUT if local else MAX_OUTPUT, effort=choice.effort,
        )
        category, summary = _answer(response, LOCAL_MAX_OUTPUT if local else MAX_OUTPUT)
        return Classification(category, summary, "llm", choice.provider, choice.model)


@dataclass
class HermesClassifier:
    hermes: Completer
    meter: UsageMeter
    purpose: Purpose = "triage"

    async def classify(self, email: Email, *, sensitive: bool, examples: Sequence[Example] = ()) -> Classification:
        if sensitive:  # 呼叫端（pause 政策）本來就不會送；這裡再擋一次，不靠呼叫端記得
            raise ClassifyError("敏感信不送 Hermes")
        response = await self.hermes.complete(self.meter, purpose=self.purpose, system=TRIAGE_SYSTEM,
                                              prompt=_prompt(email, examples))
        category, summary = _answer(response, None)
        return Classification(category, summary, "llm", response.provider, response.model)
