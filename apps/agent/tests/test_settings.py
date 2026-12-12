"""P4-4：設定頁（金鑰只讀、模式驗證與儲存、上限、每月上限降級、用量）。"""

import asyncio
from datetime import UTC, datetime
from decimal import Decimal

import httpx2
import pytest
from fastapi import FastAPI
from pydantic import ValidationError
from sqlalchemy import delete

from agent.core.api import mount
from agent.core.chat import BadRequest, ChatService
from agent.core.settings import Budget, ChatConfig, SettingsError, SettingsService, SettingsStore, validate_mode
from agent.db.tables import Conversation, ModelMode, UsageLog
from agent.providers.keys import key_hint, provider_keys
from agent.providers.messages import TextBlock
from agent.providers.registry import MenuItem
from agent.providers.routing import DEFAULT_MODES
from tests.test_chat import HAIKU, service, with_db
from tests.test_loop import ScriptedAdapter, reply
from tests.test_triage import needs_db

NOW = datetime(2030, 3, 6, 4, 0, tzinfo=UTC)  # 台北 3/6 中午；用未來的月份，才不會混到資料庫裡的真實用量
KNOWN = {("anthropic", "claude-haiku-5-5"), ("anthropic", "claude-sonnet-5-5"), ("gemini", "gemini-3.8-flash"),
         ("ollama", "qwen3:4b")}


# ---- 金鑰（決策 #48） ----

def test_provider_keys_reads_only_model_keys(tmp_path, monkeypatch):
    f = tmp_path / "secrets.env"
    f.write_text("# 註解\nN8N_DB_PASSWORD=db\nANTHROPIC_API_KEY=old\nANTHROPIC_API_KEY= sk-ant-new1234 \n"
                 "GEMINI_API_KEY=\nLINE_CHANNEL_SECRET=x\n", encoding="utf-8")
    assert provider_keys(f) == {"anthropic": "sk-ant-new1234"}  # 最後一行為準、空值當沒設定、其他秘密不讀
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-env-key")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert provider_keys(tmp_path / "missing.env") == {"gemini": "AIza-env-key"}


def test_key_hint_shows_only_last_four():
    assert key_hint("sk-ant-api03-abcdefgh1234") == "…1234"
    assert key_hint("short") == "…"
    assert key_hint(None) is None


# ---- 模式驗證 ----

def test_validate_mode_accepts_reordered_candidates():
    spec = validate_mode("fast", [["gemini", "gemini-3.8-flash"], ["anthropic", "claude-haiku-5-5"]], "low", None, KNOWN)
    assert spec.candidates == (("gemini", "gemini-3.8-flash"), ("anthropic", "claude-haiku-5-5"))
    assert spec.label == DEFAULT_MODES["fast"].label


@pytest.mark.parametrize(("mode", "candidates", "effort", "fallback", "message"), [
    ("turbo", [["anthropic", "claude-haiku-5-5"]], None, None, "沒有這個模式"),
    ("fast", [], None, None, "至少要有一個"),
    ("fast", [["anthropic", "gpt-9"]], None, None, "模型清單裡沒有"),
    ("fast", [["anthropic", "claude-haiku-5-5"]] * 2, None, None, "重複"),
    ("fast", [["anthropic", "claude-haiku-5-5"]], "ultra", None, "思考程度"),
    ("fast", [["anthropic", "claude-haiku-5-5"]], None, "fast", "不能是自己"),
    ("fast", [["anthropic", "claude-haiku-5-5"]], None, "nope", "沒有這個備援"),
    # 敏感信件一律走本地：本地模式放雲端模型或設備援都會讓敏感內容上雲
    ("local", [["ollama", "qwen3:4b"], ["anthropic", "claude-haiku-5-5"]], None, None, "只能放本機"),
    ("local", [["ollama", "qwen3:4b"]], None, "fast", "不能設備援"),
])
def test_validate_mode_rejects(mode, candidates, effort, fallback, message):
    with pytest.raises(SettingsError, match=message):
        validate_mode(mode, candidates, effort, fallback, KNOWN)


def test_budget_bounds():
    assert Budget().chat_limits.max_steps == 25
    assert Budget(monthly_usd=None).monthly_usd is None
    for bad in ({"chat_max_steps": 0}, {"chat_max_cost_usd": "0"}, {"monthly_usd": "-1"}):
        with pytest.raises(ValidationError):
            Budget.model_validate(bad)


# ---- 每月上限：對話一律改用快速模式 ----

def test_capped_month_forces_fast_mode_even_for_pinned_model():
    class Deps:
        async def available(self):
            return {HAIKU, ("anthropic", "claude-opus-5-5")}

    chat = ChatService.__new__(ChatService)
    chat.deps = Deps()
    convo = Conversation(id="c", title="t", mode="deep", model="anthropic/claude-opus-5-5")
    capped = ChatConfig(modes=DEFAULT_MODES, limits=Budget().chat_limits, capped=True)
    choice = asyncio.run(chat.choose(convo, capped))
    assert (choice.provider, choice.model, choice.mode) == (*HAIKU, "fast")
    free = ChatConfig(modes=DEFAULT_MODES, limits=Budget().chat_limits, capped=False)
    assert asyncio.run(chat.choose(convo, free)).model == "claude-opus-5-5"

    class NoFast(Deps):
        async def available(self):
            return {("anthropic", "claude-opus-5-5")}

    chat.deps = NoFast()
    with pytest.raises(BadRequest, match="本月費用已達上限"):
        asyncio.run(chat.choose(convo, capped))


# ---- 真實資料庫 ----

def usage(at: datetime, cost: str, purpose: str = "chat", model: str = "claude-haiku-5-5") -> UsageLog:
    return UsageLog(created_at=at, provider="anthropic", model=model, purpose=purpose, streamed=False, status="ok",
                    input_tokens=100, output_tokens=10, cache_read_tokens=0, cache_write_tokens=0,
                    cost_usd=Decimal(cost), latency_ms=1)


@needs_db
def test_store_modes_budget_and_month_cap():
    async def test(maker):
        async with maker.begin() as s:  # 正式環境可能改過模式（例：決策 #118）；交易最後 rollback，不影響正式設定
            await s.execute(delete(ModelMode))
        store = SettingsStore(maker, now=lambda: NOW)
        assert await store.modes() == DEFAULT_MODES and await store.customized() == set()
        spec = validate_mode("balanced", [["gemini", "gemini-3.8-flash"]], "high", "fast", KNOWN)
        await store.save_mode("balanced", spec)
        await store.save_mode("balanced", spec)  # 重存同一份不會出錯
        modes = await store.modes()
        assert modes["balanced"] == spec and modes["fast"] == DEFAULT_MODES["fast"]
        assert await store.customized() == {"balanced"}
        await store.reset_mode("balanced")
        assert await store.modes() == DEFAULT_MODES

        await store.save_budget(Budget(chat_max_steps=10, monthly_usd=Decimal("0.5")))
        assert (await store.budget()).chat_max_steps == 10
        async with maker.begin() as s:
            s.add_all([
                usage(datetime(2030, 2, 28, 15, 59, tzinfo=UTC), "9"),  # 台北 2/28 23:59：上個月，不算
                usage(datetime(2030, 2, 28, 16, 0, tzinfo=UTC), "0.3"),  # 台北 3/1 00:00：本月第一筆
                usage(NOW, "0.15", purpose="triage"),
            ])
        assert await store.month_spent() == Decimal("0.45")
        cfg = await store.chat_config()
        assert not cfg.capped and cfg.limits.max_steps == 10
        async with maker.begin() as s:
            s.add(usage(NOW, "0.05"))
        assert (await store.chat_config()).capped  # 剛好到上限就降級

        report = await store.usage(days=7)
        assert [d["date"] for d in report["days"]][-1] == "2030-03-06" and len(report["days"]) == 7
        assert report["days"][-1]["by_purpose"] == {"triage": "0.150000", "chat": "0.050000"}
        assert report["month"]["spent"] == "0.500000" and report["month"]["capped"] is True
        assert report["month"]["by_model"][0]["calls"] == 3

    with_db(test)


@needs_db
def test_settings_http_api():
    async def test(maker):
        chat, _ = service(maker, ScriptedAdapter([reply(TextBlock(text="hi"), stop="end_turn")]))
        menu = [MenuItem(provider=p, model_id=m, label=m, selectable=True) for p, m in sorted(KNOWN)]
        reloads = []

        async def load_menu():
            return menu

        async def reload():
            reloads.append(1)
            return []

        app = FastAPI()

        async def models():
            return {}

        store = SettingsStore(maker, now=lambda: NOW)
        mount(app, chat, models, SettingsService(store, maker, load_menu, reload))
        async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://127.0.0.1:8100") as h:
            body = (await h.get("/api/settings")).json()
            assert [p["name"] for p in body["providers"]] == ["anthropic", "gemini", "ollama"]
            assert all("key" not in p for p in body["providers"])  # 只有 key_hint，不回傳金鑰
            assert {m["id"] for m in body["modes"]} == set(DEFAULT_MODES)
            haiku = next(m for m in body["models"] if m["model_id"] == "claude-haiku-5-5")
            assert haiku["price"] == {"input": "0.10", "output": "0.50"}

            bad = await h.put("/api/settings/modes/local", json={"candidates": [["anthropic", "claude-haiku-5-5"]]})
            assert bad.status_code == 400 and "本機" in bad.json()["error"]
            ok = await h.put("/api/settings/modes/fast", json={"candidates": [["gemini", "gemini-3.8-flash"]],
                                                                 "effort": "low"})
            fast = next(m for m in ok.json()["modes"] if m["id"] == "fast")
            assert fast["customized"] and fast["candidates"] == [["gemini", "gemini-3.8-flash"]]
            reset = await h.delete("/api/settings/modes/fast")
            assert not next(m for m in reset.json()["modes"] if m["id"] == "fast")["customized"]

            assert (await h.put("/api/settings/budget", json={"chat_max_steps": 0})).status_code == 422
            saved = await h.put("/api/settings/budget", json={"chat_max_steps": 12, "monthly_usd": None})
            assert saved.json()["budget"]["chat_max_steps"] == 12 and saved.json()["budget"]["monthly_usd"] is None

            assert (await h.post("/api/settings/providers/refresh")).status_code == 200 and reloads == [1]
            assert len((await h.get("/api/usage?days=3")).json()["days"]) == 3
            assert (await h.get("/api/settings", headers={"origin": "https://evil.example"})).status_code == 403

    with_db(test)
