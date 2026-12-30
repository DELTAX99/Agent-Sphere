"""LLMClient protocol, conversation types, and ScriptedLLM for deterministic tests."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field


class LLMError(RuntimeError):
    """Raised when an LLM call fails."""


class RetryableLLMError(LLMError):
    """Raised on transient rate-limit (429) or server (5xx) errors."""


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
