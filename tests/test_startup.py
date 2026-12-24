"""Startup logging."""

import logging

from src.backend.main import log_startup_config


def test_startup_log_lists_env_var_names_but_never_values(monkeypatch, caplog):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-very-secret-value")
    monkeypatch.setenv("APP_API_KEY", "app-very-secret-value")
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:db-very-secret@host/db")
    monkeypatch.delenv("ALLOWED_ORIGINS", raising=False)
    monkeypatch.setenv("RENDER_GIT_COMMIT", "abcdef1234567890")

    with caplog.at_level(logging.INFO, logger="src.backend.main"):
        log_startup_config()

    assert "Starting commit abcdef1" in caplog.text
    assert "OPENAI_API_KEY" in caplog.text and "DATABASE_URL" in caplog.text
    assert "Optional env vars not set:" in caplog.text and "ALLOWED_ORIGINS" in caplog.text
    assert "very-secret" not in caplog.text


def test_startup_log_warns_when_app_api_key_missing(monkeypatch, caplog):
    monkeypatch.delenv("APP_API_KEY", raising=False)
    with caplog.at_level(logging.INFO, logger="src.backend.main"):
        log_startup_config()
    assert "Required env var APP_API_KEY is not set." in caplog.text
