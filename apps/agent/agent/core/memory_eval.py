"""P6-7 記憶評估（決策 #108–#115）：測試集格式、計分與挑門檻。讀寫資料庫的部分在 scripts/eval_memory.py。

測試集（~/.config/mail-agent/evals/memory/set.json，本機 600、不進 git）：
    {"memories": [{"key": "uber-invoice", "subject": "Uber 電子發票", "content": "…", "emails": ["…"]}],
     "questions": [{"q": "Uber 的發票是誰寄的？", "expect": ["uber-invoice"]},
                   {"q": "明天台北會下雨嗎？", "expect": []}]}
expect 是空的＝無關題：帶出任何一筆測試記憶就算洩漏。命中題要 expect 裡的每一筆都帶到才算命中。
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

EVAL_DIR = Path(os.environ.get("MAIL_AGENT_MEMORY_EVAL_DIR", Path.home() / ".config/mail-agent/evals/memory"))
HIT_TARGET = 0.85  # 企劃書：命中率 ≥ 85%
SWEEP = tuple(round(0.40 + 0.025 * i, 3) for i in range(19))  # 0.40～0.85


@dataclass(frozen=True)
class EvalMemory:
    key: str
    subject: str
    content: str
    emails: tuple[str, ...] = ()


@dataclass(frozen=True)
class Question:
    q: str
    expect: frozenset[str]

    @property
    def unrelated(self) -> bool:
        return not self.expect


@dataclass(frozen=True)
class EvalSet:
    memories: tuple[EvalMemory, ...]
    questions: tuple[Question, ...]


def parse_set(data: Mapping[str, Any]) -> EvalSet:
    memories = tuple(EvalMemory(m["key"], m["subject"], m["content"], tuple(e.lower() for e in m.get("emails", ())))
                     for m in data["memories"])
    keys = [m.key for m in memories]
    if len(set(keys)) != len(keys):
        raise ValueError("記憶的 key 重複")
    questions = tuple(Question(x["q"], frozenset(x.get("expect", ()))) for x in data["questions"])
    unknown = {k for x in questions for k in x.expect} - set(keys)
    if unknown:
        raise ValueError(f"題目引用了不存在的記憶：{sorted(unknown)}")
    return EvalSet(memories, questions)


def load_set(path: Path = EVAL_DIR / "set.json") -> EvalSet:
    return parse_set(json.loads(path.read_text(encoding="utf-8")))


@dataclass(frozen=True)
class Score:
    threshold: float
    hit: float  # 命中題的命中率
    leaks: int  # 無關題裡帶出測試記憶的題數
    missed: tuple[str, ...]
    leaked: tuple[str, ...]
    extra: int  # 命中題多帶的、不在 expect 裡的記憶筆數（參考用）


def score(threshold: float, questions: Sequence[Question], got: Mapping[str, set[str]]) -> Score:
    """got：每題帶出的測試記憶 key。"""
    related = [x for x in questions if not x.unrelated]
    missed = tuple(x.q for x in related if not x.expect <= got[x.q])
    leaked = tuple(x.q for x in questions if x.unrelated and got[x.q])
    extra = sum(len(got[x.q] - x.expect) for x in related)
    hit = (len(related) - len(missed)) / len(related) if related else 0.0
    return Score(threshold, hit, len(leaked), missed, leaked, extra)


def pick(scores: Sequence[Score], target: float = HIT_TARGET) -> float | None:
    """#115：命中 ≥ 目標且 0 洩漏的門檻裡，取最長連續區間的中間值；沒有就回 None（先修檢索再掃）。"""
    runs: list[list[float]] = []
    previous = False
    for sc in sorted(scores, key=lambda x: x.threshold):
        ok = sc.hit >= target and sc.leaks == 0
        if ok and previous:
            runs[-1].append(sc.threshold)
        elif ok:
            runs.append([sc.threshold])
        previous = ok
    if not runs:
        return None
    best = max(runs, key=len)
    return best[(len(best) - 1) // 2]


# ---- 修正範例（procedural.EXAMPLE_SIMILARITY）----
# 用 P3-6 標好的信模擬：每封信都當成一筆已確認的修正範例（使用者改成它的標註），
# 照 Procedures.examples 的規則取（同寄件人優先、其他要過門檻、最多 5 筆），看門檻帶進來的對不對。


@dataclass(frozen=True)
class Mail:
    id: str
    sender: str
    label: str
    vector: tuple[float, ...]


def _cos(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))  # bge-m3 回的是單位向量


def example_scores(mails: Sequence[Mail], thresholds: Iterable[float], *, limit: int = 5) -> list[Score]:
    """只看門檻管得到的部分（同寄件人的範例不論相似度都會帶、而且排前面）：
    命中：沒有同寄件人範例、但有同類信可取的信（新寄件人），前 limit 筆裡至少一筆同類。
    洩漏：門檻帶進來的其他寄件人範例裡有不同類的（任何信都算）。"""
    sims = {(a.id, b.id): _cos(a.vector, b.vector) for a in mails for b in mails if a.id != b.id}

    def same(q: Mail, m: Mail) -> bool:
        return bool(q.sender) and q.sender == m.sender

    out = []
    for t in thresholds:
        missed, leaked, extra, related = [], [], 0, 0
        for q in mails:
            others = [m for m in mails if m.id != q.id]
            near = [m for m in others if same(q, m) or sims[(q.id, m.id)] >= t]
            near.sort(key=lambda m: (not same(q, m), -sims[(q.id, m.id)]))
            top = near[:limit]
            if not any(same(q, m) for m in others) and any(m.label == q.label for m in others):
                related += 1
                if not any(m.label == q.label for m in top):
                    missed.append(q.id)
            wrong = [m for m in top if not same(q, m) and m.label != q.label]
            if wrong:
                leaked.append(q.id)
                extra += len(wrong)
        out.append(Score(t, (related - len(missed)) / related if related else 0.0, len(leaked), tuple(missed),
                         tuple(leaked), extra))
    return out
