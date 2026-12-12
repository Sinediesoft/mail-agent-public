"""不可信內容的共用處理：標記、改寫假標記、截斷（企劃書 §15 提示注入對策）。"""

from __future__ import annotations

import re

RAW_LIMIT = 4000
# 外部內容裡的假標記：不可信區塊的外層標記，以及系統注入的長期記憶（P6-3）與送審狀態（P7-1）區塊
_TAG = re.compile(r"<(/?)(untrusted_[a-z_]*|memories|approvals)", re.IGNORECASE)


def neutralize(text: str) -> str:
    """把內容裡的 <untrusted_…>、<memories> 標記改成全形角括號，讓它無法關閉外層標記、也無法假冒記憶。"""
    return _TAG.sub(lambda m: f"＜{m.group(1)}{m.group(2)}", text)


def truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit].rstrip()}\n…（已截斷，全文 {len(text):,} 字）"


def wrap_tool_result(tool: str, text: str, limit: int = RAW_LIMIT) -> str:
    """沒有專屬整理方式的工具結果：截斷後整段標成不可信。"""
    return f'<untrusted_tool_result tool="{tool}">\n{neutralize(truncate(text, limit))}\n</untrusted_tool_result>'
