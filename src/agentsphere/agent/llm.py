"""LLMClient protocol, ScriptedLLM, price table, and OpenAI-compatible provider adapter."""

from __future__ import annotations

import json
import re
import time
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol

import requests
import yaml
from pydantic import BaseModel, ConfigDict, Field

from agentsphere.config import Settings
from agentsphere.models import AgentConfig

PROVIDER_BASE_URLS: dict[str, str] = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "openai": "https://api.openai.com/v1",
    "ollama": "http://127.0.0.1:11434/v1",
}

_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_DEFAULT_MAX_RETRIES = 3
_DEFAULT_BACKOFF_BASE_S = 1.0
_DEFAULT_MAX_BACKOFF_S = 65.0
_RETRY_IN_BODY_PATTERN = re.compile(r"(?i)retry(?:\s+again)?\s+in\s+(\d+(?:\.\d+)?)\s*s")


class LLMError(RuntimeError):
    """Raised when an LLM call fails."""


class RetryableLLMError(LLMError):
    """Raised on transient rate-limit (429) or server (5xx) errors after retries."""


class ToolDefinition(BaseModel):
    """Tool metadata discovered from the MCP server and passed to the LLM."""

    name: str = Field(min_length=1)
    description: str = ""
    input_schema: dict[str, Any] = Field(default_factory=dict)


class ToolCall(BaseModel):
    """Single tool invocation requested by the LLM."""

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    extra_content: dict[str, Any] | None = None


class Message(BaseModel):
    """Single message in the agent conversation history."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    tool_name: str | None = None
    is_error: bool = False


class TokenUsage(BaseModel):
    """Input and output token counts reported for one LLM completion."""

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class LLMResponse(BaseModel):
    """Structured output returned by LLMClient.complete."""

    text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    cost_usd: float = Field(default=0.0, ge=0.0)


class ModelPrice(BaseModel):
    """Per-million-token pricing for one model."""

    model_config = ConfigDict(extra="forbid")

    input_per_1m_usd: float = Field(ge=0.0)
    output_per_1m_usd: float = Field(ge=0.0)


class PriceTable(BaseModel):
    """Price table loaded from configs/prices.yaml for per-call cost calculation."""

    model_config = ConfigDict(extra="forbid")

    models: dict[str, ModelPrice] = Field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: Path) -> PriceTable:
        """Load and validate a PriceTable from a YAML file."""
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            msg = f"Price file at {path} must define a YAML mapping"
            raise ValueError(msg)
        return cls.model_validate(raw)

    def lookup(self, model: str) -> ModelPrice | None:
        """Look up model pricing by exact name or stripped provider/free suffix."""
        if model in self.models:
            return self.models[model]
        normalized = model.split("/")[-1].removesuffix(":free")
        return self.models.get(normalized)

    def calculate_cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        """Calculate USD cost for a completion from token counts."""
        price = self.lookup(model)
        if price is None:
            return 0.0
        cost = (input_tokens / 1_000_000.0) * price.input_per_1m_usd + (
            output_tokens / 1_000_000.0
        ) * price.output_per_1m_usd
        return round(cost, 8)


class LLMClient(Protocol):
    """Narrow protocol implemented by ScriptedLLM and real model provider adapters."""

    def complete(
        self,
        messages: list[Message],
        tools: list[ToolDefinition],
    ) -> LLMResponse: ...


class ScriptedLLM:
    """Deterministic LLMClient that replays fixed responses with zero API cost."""

    def __init__(
        self,
        responses: Sequence[LLMResponse | Exception],
        *,
        delay_s: float = 0.0,
    ) -> None:
        if delay_s < 0:
            msg = "delay_s must be non-negative"
            raise ValueError(msg)
        self._responses: list[LLMResponse | Exception] = list(responses)
        self._delay_s = delay_s
        self._index = 0
        self.calls: list[tuple[list[Message], list[ToolDefinition]]] = []

    def complete(
        self,
        messages: list[Message],
        tools: list[ToolDefinition],
    ) -> LLMResponse:
        self.calls.append((list(messages), list(tools)))
        if self._delay_s > 0:
            time.sleep(self._delay_s)
        if self._index >= len(self._responses):
            msg = f"ScriptedLLM exhausted after {len(self._responses)} response(s)"
            raise LLMError(msg)
        item = self._responses[self._index]
        self._index += 1
        if isinstance(item, Exception):
            raise item
        return item


class _HTTPResponseLike(Protocol):
    @property
    def status_code(self) -> int: ...

    @property
    def headers(self) -> Any: ...

    @property
    def text(self) -> str: ...

    def json(self) -> Any: ...


PostFn = Callable[..., _HTTPResponseLike]


def _sanitize_schema_for_provider(
    schema: dict[str, Any],
    *,
    is_root: bool = True,
) -> dict[str, Any]:
    """Strip JSON Schema meta-keys that some OpenAI-compatible endpoints reject."""
    cleaned: dict[str, Any] = {}
    for key, value in schema.items():
        if key in ("$schema", "additionalProperties", "title"):
            continue
        if key == "properties" and isinstance(value, dict):
            cleaned[key] = {
                prop_name: (
                    _sanitize_schema_for_provider(prop_schema, is_root=False)
                    if isinstance(prop_schema, dict)
                    else prop_schema
                )
                for prop_name, prop_schema in value.items()
            }
        elif isinstance(value, dict):
            cleaned[key] = _sanitize_schema_for_provider(value, is_root=False)
        elif isinstance(value, list):
            cleaned[key] = [
                _sanitize_schema_for_provider(item, is_root=False)
                if isinstance(item, dict)
                else item
                for item in value
            ]
        else:
            cleaned[key] = value
    if is_root and "type" not in cleaned:
        cleaned["type"] = "object"
    return cleaned


def _format_messages(messages: list[Message]) -> list[dict[str, Any]]:
    formatted: list[dict[str, Any]] = []
    for msg in messages:
        if msg.role in ("system", "user"):
            formatted.append({"role": msg.role, "content": msg.content})
        elif msg.role == "assistant":
            entry: dict[str, Any] = {"role": "assistant"}
            if msg.content:
                entry["content"] = msg.content
            elif not msg.tool_calls:
                entry["content"] = ""
            if msg.tool_calls:
                formatted_calls: list[dict[str, Any]] = []
                for tc in msg.tool_calls:
                    tc_payload: dict[str, Any] = {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                    }
                    if tc.extra_content is not None:
                        tc_payload["extra_content"] = tc.extra_content
                    formatted_calls.append(tc_payload)
                entry["tool_calls"] = formatted_calls
            formatted.append(entry)
        elif msg.role == "tool":
            tool_entry: dict[str, Any] = {
                "role": "tool",
                "tool_call_id": msg.tool_call_id or "call_0",
                "content": msg.content,
            }
            if msg.tool_name:
                tool_entry["name"] = msg.tool_name
            formatted.append(tool_entry)
    return formatted


def _format_tools(tools: list[ToolDefinition]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": _sanitize_schema_for_provider(tool.input_schema),
            },
        }
        for tool in tools
    ]


def _extract_text(raw_content: Any) -> str:
    if raw_content is None:
        return ""
    if isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, list):
        parts: list[str] = []
        for item in raw_content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return str(raw_content)


def _parse_tool_calls(raw_tool_calls: Any) -> list[ToolCall]:
    if not isinstance(raw_tool_calls, list):
        return []
    parsed: list[ToolCall] = []
    for item in raw_tool_calls:
        if not isinstance(item, dict):
            continue
        fn = item.get("function") or {}
        name = str(fn.get("name", "")).strip()
        if not name:
            continue
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError as exc:
                msg = f"Model returned invalid JSON arguments for tool {name!r}: {exc}"
                raise LLMError(msg) from exc
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            args = {}
        if not isinstance(args, dict):
            msg = f"Tool {name!r} arguments must decode to a JSON object"
            raise LLMError(msg)
        call_id = str(item.get("id") or f"call_{uuid.uuid4().hex[:8]}")
        raw_extra = item.get("extra_content")
        extra_content = raw_extra if isinstance(raw_extra, dict) else None
        parsed.append(ToolCall(id=call_id, name=name, arguments=args, extra_content=extra_content))
    return parsed


def _parse_retry_after(headers: Any, body_text: str = "") -> float | None:
    if hasattr(headers, "get"):
        val = headers.get("Retry-After") or headers.get("retry-after")
        if val is not None:
            try:
                return max(0.0, min(float(val), _DEFAULT_MAX_BACKOFF_S))
            except (TypeError, ValueError):
                pass
    if body_text:
        match = _RETRY_IN_BODY_PATTERN.search(body_text)
        if match:
            try:
                return max(0.0, min(float(match.group(1)) + 1.0, _DEFAULT_MAX_BACKOFF_S))
            except ValueError:
                pass
    return None


class OpenAICompatibleLLM:
    """Real LLMClient adapter for OpenAI-compatible /chat/completions APIs (Gemini, Groq, etc.)."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str,
        temperature: float = 0.0,
        price_table: PriceTable | None = None,
        timeout_s: float = 60.0,
        max_retries: int = _DEFAULT_MAX_RETRIES,
        backoff_base_s: float = _DEFAULT_BACKOFF_BASE_S,
        post_fn: PostFn | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        if not model.strip():
            msg = "model must not be empty"
            raise ValueError(msg)
        if not base_url.strip():
            msg = "base_url must not be empty"
            raise ValueError(msg)
        if max_retries < 0:
            msg = "max_retries must be non-negative"
            raise ValueError(msg)

        self.model = model
        self._api_key = api_key
        self._endpoint = base_url.rstrip("/") + "/chat/completions"
        self.temperature = temperature
        self._price_table = price_table or PriceTable()
        self._timeout_s = timeout_s
        self._max_retries = max_retries
        self._backoff_base_s = backoff_base_s
        self._post: PostFn = post_fn or requests.post
        self._sleep: Callable[[float], None] = sleep_fn or time.sleep

    def _scrub_secret(self, text: str) -> str:
        if self._api_key and len(self._api_key) >= 4:
            return text.replace(self._api_key, "[REDACTED]")
        return text

    def complete(
        self,
        messages: list[Message],
        tools: list[ToolDefinition],
    ) -> LLMResponse:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        body: dict[str, Any] = {
            "model": self.model,
            "messages": _format_messages(messages),
            "temperature": self.temperature,
        }
        if tools:
            body["tools"] = _format_tools(tools)
            body["tool_choice"] = "auto"

        last_error: str = ""
        for attempt in range(self._max_retries + 1):
            try:
                resp = self._post(
                    self._endpoint,
                    headers=headers,
                    json=body,
                    timeout=self._timeout_s,
                )
            except (requests.Timeout, requests.ConnectionError) as exc:
                last_error = self._scrub_secret(f"Network error calling LLM: {exc}")
                if attempt < self._max_retries:
                    delay = min(self._backoff_base_s * (2**attempt), _DEFAULT_MAX_BACKOFF_S)
                    self._sleep(delay)
                    continue
                raise RetryableLLMError(last_error) from exc
            except requests.RequestException as exc:
                raise LLMError(self._scrub_secret(f"HTTP request failed: {exc}")) from exc

            if resp.status_code in _RETRYABLE_STATUS_CODES:
                snippet = self._scrub_secret(resp.text[:300])
                last_error = f"HTTP {resp.status_code} from LLM provider: {snippet}"
                if attempt < self._max_retries:
                    retry_after = _parse_retry_after(resp.headers, resp.text)
                    delay = (
                        retry_after
                        if retry_after is not None
                        else min(self._backoff_base_s * (2**attempt), _DEFAULT_MAX_BACKOFF_S)
                    )
                    self._sleep(delay)
                    continue
                raise RetryableLLMError(last_error)

            if resp.status_code >= 400:
                snippet = self._scrub_secret(resp.text[:400])
                msg = f"HTTP {resp.status_code} from LLM provider: {snippet}"
                raise LLMError(msg)

            return self._parse_response(resp)

        raise RetryableLLMError(last_error or "LLM request failed after retries")

    def _parse_response(self, resp: _HTTPResponseLike) -> LLMResponse:
        try:
            data = resp.json()
        except ValueError as exc:
            msg = f"LLM provider returned invalid JSON: {exc}"
            raise LLMError(msg) from exc

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            msg = "LLM provider response contained no choices"
            raise LLMError(msg)

        message_obj = choices[0].get("message") or {}
        text = _extract_text(message_obj.get("content"))
        tool_calls = _parse_tool_calls(message_obj.get("tool_calls"))

        raw_usage = data.get("usage") or {}
        input_tokens = max(0, int(raw_usage.get("prompt_tokens") or 0))
        output_tokens = max(0, int(raw_usage.get("completion_tokens") or 0))
        cost_usd = self._price_table.calculate_cost(self.model, input_tokens, output_tokens)

        return LLMResponse(
            text=text,
            tool_calls=tool_calls,
            usage=TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens),
            cost_usd=cost_usd,
        )


def resolve_base_url(provider: str, override: str | None = None) -> str:
    """Resolve the OpenAI-compatible base URL for a configured provider name."""
    if override:
        return override
    key = provider.strip().lower()
    if key in PROVIDER_BASE_URLS:
        return PROVIDER_BASE_URLS[key]
    supported = ", ".join(sorted(PROVIDER_BASE_URLS))
    msg = f"Unsupported provider {provider!r}; set llm_base_url or use one of: {supported}"
    raise ValueError(msg)


def create_llm_client(
    config: AgentConfig,
    settings: Settings,
    *,
    price_table: PriceTable | None = None,
) -> OpenAICompatibleLLM:
    """Construct a configured OpenAICompatibleLLM from AgentConfig and host Settings."""
    api_key = settings.llm_api_key.get_secret_value() if settings.llm_api_key is not None else ""
    if config.provider.strip().lower() != "ollama" and not api_key:
        msg = "AGENTSPHERE_LLM_API_KEY must be set in the host environment or .env"
        raise ValueError(msg)

    base_url = resolve_base_url(config.provider, settings.llm_base_url)
    table = price_table
    if table is None and settings.prices_path.is_file():
        table = PriceTable.from_yaml(settings.prices_path)

    return OpenAICompatibleLLM(
        model=config.model,
        api_key=api_key,
        base_url=base_url,
        temperature=config.temperature,
        price_table=table,
    )
