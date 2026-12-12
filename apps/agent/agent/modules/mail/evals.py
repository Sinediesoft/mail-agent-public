"""自動判讀的評估測試集（P3-6，決策 #42、#43）：取樣、存取、計分。

真實信件與標註只存在本機 `~/.config/mail-agent/evals/triage/`（700），不進 git：
- `mails.jsonl`：每行一封 Gmail API 原始 JSON，外加 `_set`（random／supplement）
- `labels.json`：{信件 ID: 分類 或 "skip"}，使用者盲標
- `results-<時間>.json`：每次評估的逐封結果
"""

from __future__ import annotations

import json
import os
import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent.modules.mail.prompts import CATEGORIES, OTHER

EVAL_DIR = Path(os.environ.get("MAIL_AGENT_EVAL_DIR", Path.home() / ".config/mail-agent/evals/triage"))
LABELS = [*CATEGORIES, OTHER]
SKIP = "skip"
SAMPLE_SEED = 20261206


def ensure_dir(path: Path = EVAL_DIR) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    path.chmod(0o700)
    return path


def sample_ids(ids: Iterable[str], n: int, seed: int = SAMPLE_SEED) -> list[str]:
    """固定種子：同一批 ID 重抽結果一樣，測試集可重現。"""
    pool = sorted(set(ids))
    return random.Random(seed).sample(pool, min(n, len(pool)))


def _write_private(path: Path, text: str) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)


def load_mails(base: Path = EVAL_DIR) -> list[dict[str, Any]]:
    path = base / "mails.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def save_mails(mails: Sequence[dict[str, Any]], base: Path = EVAL_DIR) -> None:
    _write_private(ensure_dir(base) / "mails.jsonl", "".join(json.dumps(m, ensure_ascii=False) + "\n" for m in mails))


def load_labels(base: Path = EVAL_DIR) -> dict[str, str]:
    path = base / "labels.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_labels(labels: dict[str, str], base: Path = EVAL_DIR) -> None:
    bad = {k: v for k, v in labels.items() if v not in LABELS and v != SKIP}
    if bad:
        raise ValueError(f"不認得的標註：{bad}")
    _write_private(ensure_dir(base) / "labels.json", json.dumps(labels, ensure_ascii=False, indent=1))


# ---- 計分 ----

@dataclass(frozen=True)
class Row:
    message_id: str
    gold: str
    pred: str | None  # None＝這個分類器沒跑或出錯
    confidence: float | None = None


@dataclass(frozen=True)
class Score:
    n: int
    correct: int
    errors: int  # pred 是 None 的筆數（算答錯）
    by_category: dict[str, tuple[int, int]]  # 正確答案 → (答對, 總數)
    confusion: dict[tuple[str, str], int]  # (正確答案, 預測) → 次數，只列答錯的
    calibration: list[tuple[str, int, int]]  # (信心區間, 答對, 總數)

    @property
    def accuracy(self) -> float:
        return self.correct / self.n if self.n else 0.0


CONFIDENCE_BUCKETS = ((0.0, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.01))


def score(rows: Iterable[Row]) -> Score:
    rows = [r for r in rows if r.gold != SKIP]
    by_cat: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    confusion: Counter[tuple[str, str]] = Counter()
    for r in rows:
        by_cat[r.gold][1] += 1
        if r.pred == r.gold:
            by_cat[r.gold][0] += 1
        else:
            confusion[(r.gold, r.pred or "（錯誤）")] += 1
    calibration = []
    for lo, hi in CONFIDENCE_BUCKETS:
        inside = [r for r in rows if r.confidence is not None and lo <= r.confidence < hi]
        if inside:
            calibration.append((f"{lo:.1f}–{min(hi, 1.0):.1f}", sum(r.pred == r.gold for r in inside), len(inside)))
    return Score(
        n=len(rows), correct=sum(r.pred == r.gold for r in rows), errors=sum(r.pred is None for r in rows),
        by_category={k: (v[0], v[1]) for k, v in sorted(by_cat.items(), key=lambda kv: LABELS.index(kv[0]))},
        confusion=dict(confusion.most_common()), calibration=calibration,
    )


def cascade(jev: dict[str, Row], fallback: dict[str, Row], threshold: float) -> tuple[list[Row], int]:
    """模擬「Jev 先判、信心低於門檻交給 fallback」（決策 #32）。回傳合併後的結果與 Jev 自己決定的封數。"""
    rows, by_jev = [], 0
    for mid, j in jev.items():
        if j.pred is not None and j.confidence is not None and j.confidence >= threshold:
            rows.append(j)
            by_jev += 1
        else:
            rows.append(fallback.get(mid, Row(mid, j.gold, None)))
    return rows, by_jev
