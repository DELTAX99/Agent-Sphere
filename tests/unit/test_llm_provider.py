"""Unit tests for OpenAICompatibleLLM retries, cost calculation, and schema formatting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import requests

from agentsphere.agent import (
    LLMError,
    Message,
    OpenAICompatibleLLM,
    PriceTable,
    RetryableLLMError,
    ToolCall,
    ToolDefinition,
    create_llm_client,
)
from agentsphere.config import Settings
from agentsphere.models import AgentConfig


class _FakeHTTPResponse:
    def __init__(
        self,
        status_code: int,
        payload: dict[str, Any] | None = None,
        *,
        text: str = "",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text or (json.dumps(payload) if payload is not None else "")
        self.headers = headers or {}

    def json(self) -> Any:
        if self._payload is None:
            raise ValueError("No JSON payload")
        return self._payload


def test_price_table_from_yaml_and_cost_math() -> None:
    prices_file = Path(__file__).resolve().parents[2] / "configs" / "prices.yaml"
    table = PriceTable.from_yaml(prices_file)

    # gemini-2.5-flash: $0.30/1M input, $2.50/1M output
    cost = table.calculate_cost("gemini-2.5-flash", input_tokens=10_000, output_tokens=2_000)
    assert cost == pytest.approx(0.003 + 0.005)
    assert table.calculate_cost("google/gemini-2.5-flash:free", 10_000, 2_000) == pytest.approx(
        0.008
    )
    assert table.calculate_cost("unknown-local-model", 10_000, 2_000) == 0.0


def test_openai_compatible_llm_translates_messages_tools_and_parses_tool_calls() -> None:
    captured: list[dict[str, Any]] = []

    def fake_post(url: str, **kwargs: Any) -> _FakeHTTPResponse:
        captured.append({"url": url, **kwargs})
        return _FakeHTTPResponse(
            200,
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Inspecting file now.",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": json.dumps({"path": "app.py"}),
                                    },
                                    "extra_content": {"google": {"thought_signature": "sig-123"}},
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 200},
            },
        )

    prices_file = Path(__file__).resolve().parents[2] / "configs" / "prices.yaml"
    llm = OpenAICompatibleLLM(
        model="gemini-2.5-flash",
        api_key="test-key-12345",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        price_table=PriceTable.from_yaml(prices_file),
        post_fn=fake_post,
    )

    resp = llm.complete(
        messages=[
            Message(role="system", content="Be concise."),
            Message(role="user", content="Fix app.py"),
            Message(
                role="assistant",
                tool_calls=[
                    ToolCall(
                        id="c0",
                        name="list_files",
                        arguments={"path": "/workspace"},
                        extra_content={"google": {"thought_signature": "sig-0"}},
                    )
                ],
            ),
            Message(
                role="tool", content='{"entries": []}', tool_call_id="c0", tool_name="list_files"
            ),
        ],
        tools=[
            ToolDefinition(
                name="read_file",
                description="Read a file",
                input_schema={
                    "$schema": "https://json-schema.org/draft/2020-12/schema",
                    "type": "object",
                    "title": "ReadArgs",
                    "additionalProperties": False,
                    "properties": {"path": {"type": "string", "title": "Path"}},
                    "required": ["path"],
                },
            )
        ],
    )

    assert captured[0]["url"] == (
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    )
    sent_params = captured[0]["json"]["tools"][0]["function"]["parameters"]
    assert "$schema" not in sent_params
    assert "additionalProperties" not in sent_params
    assert "title" not in sent_params
    assert "type" not in sent_params["properties"]

    assert resp.text == "Inspecting file now."
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "read_file"
    assert resp.tool_calls[0].arguments == {"path": "app.py"}
    assert resp.tool_calls[0].extra_content == {"google": {"thought_signature": "sig-123"}}
    assert captured[0]["json"]["messages"][2]["tool_calls"][0]["extra_content"] == {
        "google": {"thought_signature": "sig-0"}
    }
    assert resp.usage.input_tokens == 1000
    assert resp.usage.output_tokens == 200
    assert resp.cost_usd == pytest.approx(0.0003 + 0.0005)


def test_openai_compatible_llm_retries_rate_limits_and_server_errors_up_to_3_times() -> None:
    attempts = 0
    sleeps: list[float] = []

    def flaky_post(_url: str, **_kwargs: Any) -> _FakeHTTPResponse:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return _FakeHTTPResponse(429, text="rate limit", headers={"Retry-After": "2"})
        if attempts == 2:
            return _FakeHTTPResponse(503, text="service unavailable")
        if attempts == 3:
            raise requests.Timeout("read timed out")
        return _FakeHTTPResponse(
            200,
            {
                "choices": [{"message": {"content": "Recovered!"}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10},
            },
        )

    llm = OpenAICompatibleLLM(
        model="gemini-2.5-flash",
        api_key="secret-key",
        base_url="https://example.test/v1",
        max_retries=3,
        backoff_base_s=1.0,
        post_fn=flaky_post,
        sleep_fn=sleeps.append,
    )

    resp = llm.complete([Message(role="user", content="hi")], [])
    assert resp.text == "Recovered!"
    assert attempts == 4
    assert sleeps == [2.0, 2.0, 4.0]


def test_openai_compatible_llm_parses_gemini_retry_in_body_hint() -> None:
    sleeps: list[float] = []
    calls = 0

    def rate_limited_once(_url: str, **_kwargs: Any) -> _FakeHTTPResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return _FakeHTTPResponse(429, text="Quota exceeded. Please retry in 14.5s.")
        return _FakeHTTPResponse(
            200,
            {
                "choices": [{"message": {"content": "OK after wait"}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5},
            },
        )

    llm = OpenAICompatibleLLM(
        model="gemini-3.5-flash-lite",
        api_key="secret",
        base_url="https://example.test/v1",
        post_fn=rate_limited_once,
        sleep_fn=sleeps.append,
    )
    resp = llm.complete([Message(role="user", content="hi")], [])
    assert resp.text == "OK after wait"
    assert sleeps == [15.5]


def test_openai_compatible_llm_raises_after_exhausting_retries_and_fails_fast_on_401() -> None:
    sleeps: list[float] = []
    always_503 = OpenAICompatibleLLM(
        model="gemini-2.5-flash",
        api_key="AIzaSySecretKey1234567890",
        base_url="https://example.test/v1",
        max_retries=3,
        backoff_base_s=0.5,
        post_fn=lambda _u, **_kw: _FakeHTTPResponse(503, text="down"),
        sleep_fn=sleeps.append,
    )
    with pytest.raises(RetryableLLMError, match="HTTP 503"):
        always_503.complete([Message(role="user", content="hi")], [])
    assert sleeps == [0.5, 1.0, 2.0]

    auth_calls = 0

    def fail_auth(_url: str, **_kwargs: Any) -> _FakeHTTPResponse:
        nonlocal auth_calls
        auth_calls += 1
        return _FakeHTTPResponse(401, text="invalid key AIzaSySecretKey1234567890")

    bad_auth = OpenAICompatibleLLM(
        model="gemini-2.5-flash",
        api_key="AIzaSySecretKey1234567890",
        base_url="https://example.test/v1",
        post_fn=fail_auth,
    )
    with pytest.raises(LLMError) as exc_info:
        bad_auth.complete([Message(role="user", content="hi")], [])
    assert auth_calls == 1
    assert "AIzaSySecretKey1234567890" not in str(exc_info.value)


def test_create_llm_client_requires_api_key_for_remote_providers() -> None:
    cfg = AgentConfig(name="g", provider="gemini", model="gemini-2.5-flash")
    settings = Settings(_env_file=None, llm_api_key=None)
    with pytest.raises(ValueError, match="AGENTSPHERE_LLM_API_KEY"):
        create_llm_client(cfg, settings)
