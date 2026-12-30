"""Unit tests for AgentSphere host settings."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from agentsphere.config import Settings, get_settings


def test_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "AGENTSPHERE_DATABASE_URL",
        "AGENTSPHERE_API_HOST",
        "AGENTSPHERE_API_PORT",
        "AGENTSPHERE_API_TOKEN",
        "AGENTSPHERE_WORKER_CONCURRENCY",
        "AGENTSPHERE_DOCKER_RUNTIME",
        "AGENTSPHERE_LLM_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)

    settings = Settings(_env_file=None)

    assert settings.database_url == "sqlite:///agentsphere.db"
    assert settings.api_host == "127.0.0.1"
    assert settings.api_port == 8000
    assert settings.api_token is None
    assert settings.worker_concurrency == 2
    assert settings.docker_runtime is None
    assert settings.default_sandbox_image == "agentsphere-sandbox:py312"
    assert settings.tasks_dir == Path("tasks")
    assert settings.configs_dir == Path("configs")


def test_settings_from_env_and_secret_masking(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTSPHERE_API_HOST", "localhost")
    monkeypatch.setenv("AGENTSPHERE_API_PORT", "9000")
    monkeypatch.setenv("AGENTSPHERE_API_TOKEN", "super-secret-token")
    monkeypatch.setenv("AGENTSPHERE_LLM_API_KEY", "sk-live-secret-12345")
    monkeypatch.setenv("AGENTSPHERE_WORKER_CONCURRENCY", "4")
    monkeypatch.setenv("AGENTSPHERE_DOCKER_RUNTIME", "runsc")

    settings = get_settings()

    assert settings.api_host == "localhost"
    assert settings.api_port == 9000
    assert settings.worker_concurrency == 4
    assert settings.docker_runtime == "runsc"
    assert settings.api_token is not None
    assert settings.api_token.get_secret_value() == "super-secret-token"
    assert settings.llm_api_key is not None
    assert settings.llm_api_key.get_secret_value() == "sk-live-secret-12345"
    assert "super-secret-token" not in repr(settings)
    assert "sk-live-secret-12345" not in repr(settings)


@pytest.mark.parametrize("bad_host", ["0.0.0.0", "192.168.1.10", "example.com", ""])
def test_settings_rejects_non_loopback_api_host(bad_host: str) -> None:
    with pytest.raises(ValidationError, match="loopback"):
        Settings(_env_file=None, api_host=bad_host)


@pytest.mark.parametrize("bad_port", [0, -1, 70000])
def test_settings_rejects_invalid_port(bad_port: int) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, api_port=bad_port)


def test_settings_rejects_zero_concurrency() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, worker_concurrency=0)
