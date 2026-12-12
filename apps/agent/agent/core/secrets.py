"""讀取服務秘密；VPS 用獨立掛載的 *_FILE，現有 Mac 環境仍可用環境變數。"""

from __future__ import annotations

import os
from pathlib import Path


def secret_value(name: str) -> str | None:
    """有 *_FILE 時只讀該檔，不在檔案缺失時回退到環境變數。"""
    if path := os.environ.get(f"{name}_FILE"):
        return Path(path).read_text(encoding="utf-8").rstrip("\r\n") or None
    return os.environ.get(name) or None


def require_secret(name: str) -> str:
    value = secret_value(name)
    if value is None:
        raise RuntimeError(f"{name} 未設定")
    return value
