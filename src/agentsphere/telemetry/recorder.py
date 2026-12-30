"""Live telemetry event recorder with secret redaction and optional OpenTelemetry export."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from opentelemetry import trace

from agentsphere.models import CheckResult, Event, Run
from agentsphere.store.db import ResultsStore

REDACTED = "[REDACTED]"

_TOKEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Anthropic keys
    re.compile(r"sk-ant-[A-Za-z0-9_-]{10,}"),
    # OpenAI keys (legacy, project, service-account)
    re.compile(r"sk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{16,}"),
    # Google API keys
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    # GitHub personal access tokens
    re.compile(r"(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    # AWS access key IDs
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
)

_BEARER_PATTERN = re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}")
_ASSIGNMENT_PATTERN = re.compile(
    r"""(?i)\b(api[_-]?key|api[_-]?token|access[_-]?token|secret[_-]?key)\s*([=:])\s*['"]?([^\s'",;}]{6,})['"]?"""
)

_SENSITIVE_FIELD_NAMES = frozenset(
    {
        "api_key",
        "apikey",
        "api_token",
        "access_token",
        "auth_token",
        "authorization",
        "secret",
        "secret_key",
        "password",
        "llm_api_key",
    }
)


def redact_text(text: str, extra_secrets: Sequence[str] = ()) -> str:
    """Redact API keys, bearer tokens, and any configured secret values from a string."""
    result = text
    for secret in extra_secrets:
        if secret and len(secret) >= 4:
            result = result.replace(secret, REDACTED)

    for pattern in _TOKEN_PATTERNS:
        result = pattern.sub(REDACTED, result)

    result = _BEARER_PATTERN.sub(rf"\1{REDACTED}", result)
    result = _ASSIGNMENT_PATTERN.sub(rf"\1\2{REDACTED}", result)
    return result


def redact_secrets(value: Any, extra_secrets: Sequence[str] = ()) -> Any:
    """Recursively redact secrets across strings, dicts, lists, and tuples."""
    if isinstance(value, str):
        return redact_text(value, extra_secrets=extra_secrets)
    if isinstance(value, dict):
        redacted_dict: dict[Any, Any] = {}
        for k, v in value.items():
            key_lower = str(k).strip().lower()
            if key_lower in _SENSITIVE_FIELD_NAMES and isinstance(v, str) and v:
                redacted_dict[k] = REDACTED
            else:
                redacted_dict[k] = redact_secrets(v, extra_secrets=extra_secrets)
        return redacted_dict
    if isinstance(value, list):
        return [redact_secrets(item, extra_secrets=extra_secrets) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_secrets(item, extra_secrets=extra_secrets) for item in value)
    return value


class EventRecorder:
    """Writes redacted telemetry events to SQLite immediately as each event occurs."""

    def __init__(
        self,
        store: ResultsStore,
        *,
        extra_secrets: Sequence[str] = (),
        enable_otel: bool = False,
    ) -> None:
        self._store = store
        self._extra_secrets = tuple(s for s in extra_secrets if s)
        self._enable_otel = enable_otel
        self._tracer = trace.get_tracer("agentsphere") if enable_otel else None

    def on_run_start(self, run: Run) -> None:
        """Persist the initial Run record before any events are appended."""
        self._store.save_run(run)

    def record(self, ev: Event) -> Event:
        """Redact and immediately commit a single Event to the store."""
        sanitized_payload = redact_secrets(ev.payload, extra_secrets=self._extra_secrets)
        sanitized_error = (
            redact_text(ev.error, extra_secrets=self._extra_secrets)
            if ev.error is not None
            else None
        )
        sanitized = ev.model_copy(
            update={
                "payload": sanitized_payload,
                "error": sanitized_error,
            }
        )
        self._store.append_event(sanitized)

        if self._tracer is not None:
            with self._tracer.start_as_current_span(f"agentsphere.{sanitized.type.value}") as span:
                span.set_attribute("agentsphere.run_id", sanitized.run_id)
                span.set_attribute("agentsphere.seq", sanitized.seq)
                if sanitized.duration_ms is not None:
                    span.set_attribute("agentsphere.duration_ms", sanitized.duration_ms)
                if sanitized.error is not None:
                    span.set_attribute("agentsphere.error", sanitized.error)

        return sanitized

    def __call__(self, ev: Event) -> None:
        """Allow EventRecorder to be passed directly as AgentRunner's on_event callback."""
        self.record(ev)

    def on_run_finish(self, run: Run, check_results: Sequence[CheckResult]) -> None:
        """Persist redacted check results and update the final Run summary."""
        sanitized_checks = [
            item.model_copy(
                update={
                    "output": redact_text(item.output, extra_secrets=self._extra_secrets),
                }
            )
            for item in check_results
        ]
        self._store.save_check_results(sanitized_checks)
        self._store.save_run(run)
