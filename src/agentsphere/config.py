"""Environment-driven settings for the AgentSphere host control plane."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and an optional .env file.

    Secrets stay on the host and must never be forwarded into sandbox containers.
    """

    model_config = SettingsConfigDict(
        env_prefix="AGENTSPHERE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = "sqlite:///agentsphere.db"
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    api_token: SecretStr | None = None
    worker_concurrency: int = Field(default=2, ge=1, le=32)
    docker_runtime: str | None = None
    default_sandbox_image: str = "agentsphere-sandbox:py312"
    llm_provider: str = "gemini"
    llm_api_key: SecretStr | None = None
    llm_base_url: str | None = None
    prices_path: Path = Path("configs/prices.yaml")
    otel_exporter_endpoint: str | None = None
    tasks_dir: Path = Path("tasks")
    configs_dir: Path = Path("configs")

    @field_validator("api_host")
    @classmethod
    def _validate_loopback_host(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in _ALLOWED_LOOPBACK_HOSTS:
            allowed = ", ".join(sorted(_ALLOWED_LOOPBACK_HOSTS))
            msg = (
                f"api_host must be a loopback address ({allowed}); "
                f"got {value!r}. Public hosting is out of scope for v1."
            )
            raise ValueError(msg)
        return normalized


def get_settings() -> Settings:
    """Create a Settings instance from the current environment."""
    return Settings()
