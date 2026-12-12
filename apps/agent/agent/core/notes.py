"""工作筆記（P5-6，決策 #64–#68）：模型把長任務的進度記在對話之外。

一段對話一份，跨輪、跨執行都在；同一個 key 再寫就覆蓋，寫空字串就刪掉。
壓縮時在摘要後面附上 key 清單（for_summary），內容要用時模型再用 read_notes 讀；
就算前面的對話被壓掉，讀過哪幾封、每封的重點都還在，壓縮後的大小也不會跟著筆記變大。
工具在 Python 本地執行，不經 MCP；筆記內容是模型看過外部信件後寫的，交回模型時仍標成不可信資料。
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from agent.core.gate import InvalidArguments, Level, ToolCaller, ToolRule
from agent.core.untrusted import wrap_tool_result
from agent.providers.messages import ToolSpec

NOTE_CHARS = 300
TOTAL_CHARS = 30_000
BATCH = 50


@dataclass(frozen=True)
class Note:
    key: str
    text: str
    updated_at: datetime


SaveNotes = Callable[[list[Note], list[str]], Awaitable[None]]  # （寫入或覆蓋的, 刪掉的 key）


def _items(args: Mapping[str, Any]) -> list[tuple[str, str]]:
    items = args.get("items")
    if not isinstance(items, list) or not 1 <= len(items) <= BATCH:
        raise InvalidArguments(f"items 必須是 1～{BATCH} 筆的陣列")
    out = []
    for item in items:
        if not isinstance(item, dict):
            raise InvalidArguments("items 的每一筆都要是 {key, note}")
        key, note = item.get("key"), item.get("note")
        if not isinstance(key, str) or not 1 <= len(key.strip()) <= 100:
            raise InvalidArguments("key 必須是 1～100 字的字串")
        if not isinstance(note, str) or len(note) > NOTE_CHARS:
            raise InvalidArguments(f"note 必須是 {NOTE_CHARS} 字以內的字串（空字串＝刪掉這筆）")
        out.append((key.strip(), note.strip()))
    return out


def check_save(args: Mapping[str, Any]) -> None:
    _items(args)


def _wrap(name: str) -> Callable[[str], str]:
    return lambda text: wrap_tool_result(name, text, TOTAL_CHARS + 5_000)


NOTE_RULES = [
    ToolRule("save_notes", Level.READ, check_save, format=_wrap("save_notes")),
    ToolRule("read_notes", Level.READ, format=_wrap("read_notes")),
]
NOTE_TOOLS = frozenset(r.name for r in NOTE_RULES)
NOTE_SPECS = [
    ToolSpec(name="save_notes", description=(
        "寫進這段對話的工作筆記（存在對話之外，對話被壓縮也不會不見）。長任務每讀完一批就記：key 用信件 ID，"
        "note 寫一行重點與關鍵事實（人名、日期、金額、編號）；一行就是一句話，寫到句號為止；也可以用「待辦」「進度」這類 key 記整體狀態。"
        f"同一個 key 再寫會覆蓋，note 給空字串就刪掉。一次最多 {BATCH} 筆，每筆 {NOTE_CHARS} 字以內。"),
        parameters={"type": "object", "properties": {"items": {
            "type": "array", "minItems": 1, "maxItems": BATCH,
            "items": {"type": "object", "properties": {"key": {"type": "string"}, "note": {"type": "string"}},
                      "required": ["key", "note"]}}}, "required": ["items"]}),
    ToolSpec(name="read_notes", description="讀出這段對話目前所有的工作筆記。",
             parameters={"type": "object", "properties": {}}),
]


class Notebook:
    def __init__(self, notes: Iterable[Note] = (), save: SaveNotes | None = None,
                 now: Callable[[], datetime] = lambda: datetime.now(UTC)) -> None:
        self.notes = {n.key: n for n in notes}
        self._save, self._now = save, now

    def render(self) -> str:
        if not self.notes:
            return "（工作筆記是空的）"
        return "\n".join(f"- {n.key}：{n.text}" for n in self.notes.values())

    def for_summary(self) -> str:
        """壓縮時附在摘要後面的 key 清單；沒有筆記就是空字串。"""
        if not self.notes:
            return ""
        return (f"\n\n<work_notes>\n你用 save_notes 記下的工作筆記共 {len(self.notes)} 筆，key 如下；"
                f"內容是你自己寫的，可以相信，需要時用 read_notes 讀：\n{'、'.join(self.notes)}\n</work_notes>")

    async def save(self, args: Mapping[str, Any]) -> str:
        items = _items(args)
        fresh = dict(self.notes)
        for key, text in items:
            if text:
                fresh[key] = Note(key, text, self._now())
            else:
                fresh.pop(key, None)
        total = sum(len(n.key) + len(n.text) for n in fresh.values())
        if total > TOTAL_CHARS:
            raise InvalidArguments(f"工作筆記最多 {TOTAL_CHARS:,} 字，這次寫完會變 {total:,} 字；請精簡或刪掉用不到的筆記")
        written = [fresh[k] for k, t in items if t]
        removed = [k for k, t in items if not t and k in self.notes]
        if self._save:
            await self._save(written, removed)
        self.notes = fresh
        return f"已記下 {len(written)} 筆、刪掉 {len(removed)} 筆，工作筆記現在共 {len(fresh)} 筆。"

    def wrap(self, caller: ToolCaller) -> ToolCaller:
        """筆記工具在本地處理，其他照舊交給 MCP。"""

        async def call(name: str, args: dict[str, Any]) -> str:
            if name == "save_notes":
                return await self.save(args)
            if name == "read_notes":
                return self.render()
            return await caller(name, args)

        return call


def notes_json(notes: Iterable[Note]) -> list[dict[str, Any]]:
    return [{"key": n.key, "note": n.text, "updated_at": n.updated_at.isoformat()} for n in notes]

