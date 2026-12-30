"""Core Pydantic v2 data models for tasks, configs, runs, telemetry, and grading."""

from __future__ import annotations

import re
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_TASK_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
DEFAULT_TOOLS: tuple[str, ...] = ("run_command", "read_file", "write_file", "list_files")


class RunStatus(StrEnum):
    """Execution lifecycle state of a single evaluation run."""

    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    STEP_LIMIT = "step_limit"
    TOKEN_LIMIT = "token_limit"
    TIMEOUT = "timeout"
    AGENT_ERROR = "agent_error"
    INFRA_ERROR = "infra_error"


class EventType(StrEnum):
    """Telemetry event types recorded throughout a run."""

    RUN_STARTED = "run_started"
    LLM_CALL = "llm_call"
    TOOL_CALL = "tool_call"
    LIMIT_HIT = "limit_hit"
    CHECK_RESULT = "check_result"
    RUN_FINISHED = "run_finished"


class TaskLimits(BaseModel):
    """Per-run execution budgets enforced by the runner and sandbox."""

    model_config = ConfigDict(extra="forbid")

    max_steps: int = Field(default=15, ge=1)
    wall_seconds: int = Field(default=180, ge=1)
    command_seconds: int = Field(default=30, ge=1)
    max_tokens: int = Field(default=50_000, ge=1)


class CommandCheck(BaseModel):
    """Run a command inside the fresh grader container and verify its exit code."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["command"] = "command"
    run: str = Field(min_length=1)
    expect_exit: int = 0


class FileExistsCheck(BaseModel):
    """Verify that a path exists inside the graded workspace."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["file_exists"] = "file_exists"
    path: str = Field(min_length=1)


class FileContainsCheck(BaseModel):
    """Verify that a file inside the graded workspace contains expected text."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["file_contains"] = "file_contains"
    path: str = Field(min_length=1)
    text: str


class OutputEqualsCheck(BaseModel):
    """Run a command inside the grader container and compare its stdout."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["output_equals"] = "output_equals"
    run: str = Field(min_length=1)
    expected: str
    expect_exit: int = 0
    strip: bool = True


CheckSpec = Annotated[
    CommandCheck | FileExistsCheck | FileContainsCheck | OutputEqualsCheck,
    Field(discriminator="type"),
]


class TaskSpec(BaseModel):
    """Declarative task definition loaded from tasks/<task_id>/task.yaml."""

    model_config = ConfigDict(extra="forbid")

    id: str
    prompt: str = Field(min_length=1)
    image: str = Field(default="agentsphere-sandbox:py312", min_length=1)
    files: str = Field(default="files/", min_length=1)
    limits: TaskLimits = Field(default_factory=TaskLimits)
    checks: list[CheckSpec] = Field(min_length=1)

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        if not _TASK_ID_PATTERN.match(value):
            msg = f"Task id must match {_TASK_ID_PATTERN.pattern!r}; got {value!r}"
            raise ValueError(msg)
        return value

    @classmethod
    def from_yaml(cls, path: Path) -> TaskSpec:
        """Load and validate a TaskSpec from a YAML file."""
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            msg = f"Task YAML at {path} must define a mapping"
            raise ValueError(msg)
        return cls.model_validate(raw)


class AgentConfig(BaseModel):
    """Configuration for an agent under test, loaded from configs/*.yaml."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    system_prompt: str = ""
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    tools: list[str] = Field(default_factory=lambda: list(DEFAULT_TOOLS))

    @classmethod
    def from_yaml(cls, path: Path) -> AgentConfig:
        """Load and validate an AgentConfig from a YAML file."""
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            msg = f"AgentConfig YAML at {path} must define a mapping"
            raise ValueError(msg)
        return cls.model_validate(raw)


class Run(BaseModel):
    """Summary record for one trial of a task under a specific AgentConfig."""

    id: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    config_name: str = Field(min_length=1)
    trial: int = Field(ge=1)
    status: RunStatus = RunStatus.QUEUED
    passed: bool | None = None
    started_at: datetime | None = None
    ended_at: datetime | None = None
    steps: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    git_sha: str | None = None
    image_digest: str | None = None

    @model_validator(mode="after")
    def _validate_run_invariants(self) -> Run:
        if self.status == RunStatus.INFRA_ERROR and self.passed is not None:
            msg = (
                "Runs with status 'infra_error' must keep passed=None "
                "so they are excluded from pass rates"
            )
            raise ValueError(msg)
        if (
            self.started_at is not None
            and self.ended_at is not None
            and self.ended_at < self.started_at
        ):
            msg = "ended_at cannot be earlier than started_at"
            raise ValueError(msg)
        return self

    @property
    def counts_for_pass_rate(self) -> bool:
        """Return True if this run should be included in pass-rate denominators."""
        return self.status != RunStatus.INFRA_ERROR and self.passed is not None


class Event(BaseModel):
    """Single timestamped telemetry event written as a run progresses."""

    run_id: str = Field(min_length=1)
    seq: int = Field(ge=0)
    type: EventType
    timestamp: datetime
    duration_ms: float | None = Field(default=None, ge=0.0)
    payload: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class CheckResult(BaseModel):
    """Outcome of a single grader check for a run."""

    run_id: str = Field(min_length=1)
    check_index: int = Field(ge=0)
    passed: bool
    exit_code: int | None = None
    output: str = ""


class ExecResult(BaseModel):
    """Result of executing a single command inside a sandbox container."""

    exit_code: int
    stdout: str = ""
    stderr: str = ""
    truncated: bool = False
    timed_out: bool = False
    duration_ms: float = Field(default=0.0, ge=0.0)
