"""n8n → Python 內部呼叫的 HMAC 簽章（企劃書 §04、§15：/internal 要附 HMAC 簽章）。

簽的是「時間戳 + '.' + 原始 body」，時間戳差超過 5 分鐘就拒絕，擋住重播舊請求。
n8n 端用 Crypto 節點（HMAC-SHA256、hex，密鑰在加密憑證裡）算同一個值。
"""

from __future__ import annotations

import hashlib
import hmac

TIMESTAMP_HEADER = "X-Agent-Timestamp"
SIGNATURE_HEADER = "X-Agent-Signature"
MAX_SKEW_SECONDS = 300


def sign(secret: bytes, timestamp: int, body: bytes) -> str:
    digest = hmac.new(secret, f"{timestamp}.".encode() + body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def check(secret: bytes, timestamp: str | None, signature: str | None, body: bytes, now: float) -> str | None:
    """通過回 None，否則回拒絕原因（只寫進紀錄，不回給呼叫端）。"""
    if not timestamp or not signature:
        return "缺少簽章標頭"
    try:
        ts = int(timestamp)
    except ValueError:
        return "時間戳格式錯誤"
    if abs(now - ts) > MAX_SKEW_SECONDS:
        return f"時間戳相差 {int(now - ts)} 秒"
    if not hmac.compare_digest(sign(secret, ts, body), signature):
        return "簽章不符"
    return None
