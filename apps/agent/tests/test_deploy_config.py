"""VPS 的逐服務秘密檔與跨容器位址設定。"""

from pathlib import Path

import pytest

from agent.core.secrets import require_secret
from agent.db.engine import database_url
from agent.providers.keys import provider_keys


def test_secret_file_is_authoritative(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "db-password"
    path.write_text("file-value\n", encoding="utf-8")
    monkeypatch.setenv("AGENT_DB_PASSWORD", "stale-env-value")
    monkeypatch.setenv("AGENT_DB_PASSWORD_FILE", str(path))
    assert require_secret("AGENT_DB_PASSWORD") == "file-value"

    path.unlink()
    with pytest.raises(FileNotFoundError):
        require_secret("AGENT_DB_PASSWORD")


def test_database_url_uses_vps_service_address(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "db-password"
    path.write_text("example-only\n", encoding="utf-8")
    monkeypatch.setenv("AGENT_DB_PASSWORD_FILE", str(path))
    monkeypatch.setenv("AGENT_DB_HOST", "postgres")
    monkeypatch.setenv("AGENT_DB_PORT", "5433")
    url = database_url()
    assert (url.host, url.port, url.database, url.password) == ("postgres", 5433, "agent", "example-only")


def test_provider_key_file_overrides_legacy_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    legacy = tmp_path / "secrets.env"
    legacy.write_text("ANTHROPIC_API_KEY=legacy-value\n", encoding="utf-8")
    key = tmp_path / "anthropic-key"
    key.write_text("file-value\n", encoding="utf-8")
    monkeypatch.setenv("ANTHROPIC_API_KEY_FILE", str(key))
    assert provider_keys(legacy) == {"anthropic": "file-value"}

    key.unlink()
    with pytest.raises(FileNotFoundError):
        provider_keys(legacy)
