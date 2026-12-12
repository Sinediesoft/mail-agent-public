"""Opt-in Hermes client for the blank VPS. Only synthetic commands leave FastAPI."""

import json
from dataclasses import dataclass, field

import httpx2

from agent.modules.mail.sensitive import sensitive_text_reason

PROVIDER = "hermes"
MODEL = "migration-probe"
SELECTION = f"{PROVIDER}/{MODEL}"
COMMANDS = {"查一般測試信": "PROBE_READ_PUBLIC", "查敏感測試信": "PROBE_READ_PRIVATE"}
MENU_ITEM = {"provider": PROVIDER, "model_id": MODEL, "label": "Hermes 合成查信",
             "selectable": True, "note": "搬遷測試", "examples": list(COMMANDS)}


@dataclass(frozen=True)
class HermesMailProbe:
    key: str = field(repr=False)

    async def read(self, command: str, run_id: str) -> str | None:
        prompt = f"WEB_MAIL_REHEARSAL {COMMANDS[command]} {run_id}"
        async with httpx2.AsyncClient(timeout=90, trust_env=False) as client:
            response = await client.post(
                "http://hermes:8642/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.key}"},
                json={"model": "hermes-agent", "stream": False,
                      "messages": [{"role": "user", "content": prompt}]},
            )
            response.raise_for_status()
        choice = response.json()["choices"][0]
        if choice["finish_reason"] != "stop":
            raise ValueError("Hermes did not finish the synthetic turn")
        reply = json.loads(choice["message"]["content"])
        if reply == {"status": "paused"}:
            return None
        if COMMANDS[command] == "PROBE_READ_PUBLIC" and reply.get("status") == "ok":
            text = reply.get("text")
            if isinstance(text, str) and 0 < len(text.strip()) <= 4000 and not sensitive_text_reason(text):
                return text
        raise ValueError("Unexpected Hermes rehearsal result")
