"""模型供應商金鑰（決策 #48）：Mac 用 secrets.env，VPS 用逐服務秘密檔。

每次建 Adapter 或偵測連線都重讀檔案，用 set-secret.sh 換金鑰後按設定頁的「重新偵測」就生效，不必重啟服務。
只取這裡列的名稱，不把整個 secrets.env 讀進程式。明確指定的 *_FILE 優先；其餘在舊檔不存在時改用環境變數。
"""

from __future__ import annotations

import os
from pathlib import Path

from agent.core.secrets import secret_value

SECRETS_PATH = Path(os.environ.get("MAIL_AGENT_SECRETS", "~/.config/mail-agent/secrets.env")).expanduser()
KEY_NAMES = {"anthropic": "ANTHROPIC_API_KEY", "gemini": "GEMINI_API_KEY"}


def provider_keys(path: Path = SECRETS_PATH) -> dict[str, str]:
    """{供應商: 金鑰}；沒設定的供應商不在結果裡。"""
    wanted = set(KEY_NAMES.values())
    values: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            name, sep, value = line.partition("=")
            if sep and name.strip() in wanted and value.strip():
                values[name.strip()] = value.strip()  # 同名多行時以最後一行為準，和 agent.sh 一樣
    else:
        values = {n: value for n in wanted if (value := secret_value(n))}
    # VPS 逐服務掛載的檔案優先；明確指定但讀取失敗時直接報錯，不回退到舊秘密。
    for name in wanted:
        if os.environ.get(f"{name}_FILE"):
            if value := secret_value(name):
                values[name] = value
            else:
                values.pop(name, None)
    return {provider: values[name] for provider, name in KEY_NAMES.items() if name in values}


def key_hint(key: str | None) -> str | None:
    """給前端看的遮罩：只留末 4 碼。"""
    if not key:
        return None
    return "…" + key[-4:] if len(key) > 8 else "…"
