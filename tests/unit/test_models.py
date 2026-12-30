"""Unit tests for AgentSphere Pydantic v2 data models."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from agentsphere.models import (
    AgentConfig,
    CheckResult,
    CommandCheck,
    Event,
    EventType,
    ExecResult,
    FileContainsCheck,
    FileExistsCheck,
    OutputEqualsCheck,
    Run,
    RunStatus,
    TaskSpec,
)

SPEC_TASK_YAML = """\
id: fix-off-by-one
prompt: "The tests in /workspace fail. Fix the bug."
image: agentsphere-sandbox:py312
files: files/
limits:
  max_steps: 15
  wall_seconds: 180
  command_seconds: 30
  max_tokens: 50000
checks:
  - type: command
    run: python -I /grader/check.py
    expect_exit: 0
  - type: file_contains
    path: /workspace/app.py
    text: "def paginate"
"""


def test_task_spec_from_yaml_matches_spec_example(tmp_path: Path) -> None:
    task_file = tmp_path / "task.yaml"
    task_file.write_text(SPEC_TASK_YAML, encoding="utf-8")

    task = TaskSpec.from_yaml(task_file)

    assert task.id == "fix-off-by-one"
    assert task.image == "agentsphere-sandbox:py312"
    assert task.files == "files/"
    assert task.limits.max_steps == 15
    assert task.limits.wall_seconds == 180
    assert task.limits.command_seconds == 30
    assert task.limits.max_tokens == 50_000
    assert len(task.checks) == 2
    assert isinstance(task.checks[0], CommandCheck)
    assert task.checks[0].run == "python -I /grader/check.py"
    assert task.checks[0].expect_exit == 0
    assert isinstance(task.checks[1], FileContainsCheck)
    assert task.checks[1].path == "/workspace/app.py"
    assert task.checks[1].text == "def paginate"


def test_task_spec_supports_all_four_check_types() -> None:
    task = TaskSpec.model_validate(
        {
            "id": "all-checks",
            "prompt": "Solve the task.",
            "checks": [
                {"type": "command", "run": "pytest -q"},
                {"type": "file_exists", "path": "/workspace/out.csv"},
                {"type": "file_contains", "path": "/workspace/out.csv", "text": "total"},
                {"type": "output_equals", "run": "python /workspace/main.py", "expected": "42"},
            ],
        }
    )

    assert isinstance(task.checks[0], CommandCheck)
    assert isinstance(task.checks[1], FileExistsCheck)
    assert isinstance(task.checks[2], FileContainsCheck)
    assert isinstance(task.checks[3], OutputEqualsCheck)
    assert task.checks[3].strip is True


@pytest.mark.parametrize("bad_id", ["", "Fix_Bug", "../escape", "has space"])
def test_task_spec_rejects_invalid_id(bad_id: str) -> None:
    with pytest.raises(ValidationError):
        TaskSpec.model_validate(
            {
                "id": bad_id,
                "prompt": "Do work",
                "checks": [{"type": "file_exists", "path": "/workspace/a.txt"}],
            }
        )


def test_task_spec_rejects_empty_checks_and_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        TaskSpec.model_validate({"id": "no-checks", "prompt": "Do work", "checks": []})

    with pytest.raises(ValidationError):
        TaskSpec.model_validate(
            {
                "id": "extra-field",
                "prompt": "Do work",
                "checks": [{"type": "file_exists", "path": "/workspace/a.txt"}],
                "unexpected": True,
            }
        )


def test_agent_config_from_yaml(tmp_path: Path) -> None:
    config_file = tmp_path / "baseline.yaml"
    config_file.write_text(
        """\
name: baseline
provider: anthropic
model: claude-sonnet
system_prompt: "Solve the task carefully."
temperature: 0.2
tools:
  - run_command
  - read_file
""",
        encoding="utf-8",
    )

    cfg = AgentConfig.from_yaml(config_file)

    assert cfg.name == "baseline"
    assert cfg.provider == "anthropic"
    assert cfg.model == "claude-sonnet"
    assert cfg.temperature == 0.2
    assert cfg.tools == ["run_command", "read_file"]


def test_agent_config_rejects_invalid_temperature() -> None:
    with pytest.raises(ValidationError):
        AgentConfig(name="bad", provider="openai", model="gpt", temperature=2.5)


def test_run_keeps_passed_separate_from_status() -> None:
    now = datetime.now(UTC)
    run = Run(
        id="run-1",
        task_id="fix-off-by-one",
        config_name="baseline",
        trial=1,
        status=RunStatus.STEP_LIMIT,
        passed=True,
        started_at=now,
        ended_at=now + timedelta(seconds=12),
        steps=15,
        input_tokens=1000,
        output_tokens=250,
        cost_usd=0.015,
    )

    assert run.status is RunStatus.STEP_LIMIT
    assert run.passed is True
    assert run.counts_for_pass_rate is True


def test_run_infra_error_excluded_from_pass_rate() -> None:
    run = Run(
        id="run-2",
        task_id="fix-off-by-one",
        config_name="baseline",
        trial=1,
        status=RunStatus.INFRA_ERROR,
        passed=None,
    )
    assert run.counts_for_pass_rate is False

    with pytest.raises(ValidationError, match="infra_error"):
        Run(
            id="run-3",
            task_id="fix-off-by-one",
            config_name="baseline",
            trial=1,
            status=RunStatus.INFRA_ERROR,
            passed=False,
        )


def test_run_rejects_ended_before_started() -> None:
    now = datetime.now(UTC)
    with pytest.raises(ValidationError, match="ended_at"):
        Run(
            id="run-4",
            task_id="fix-off-by-one",
            config_name="baseline",
            trial=1,
            started_at=now,
            ended_at=now - timedelta(seconds=1),
        )


def test_event_check_result_and_exec_result_models() -> None:
    event = Event(
        run_id="run-1",
        seq=0,
        type=EventType.TOOL_CALL,
        timestamp=datetime.now(UTC),
        duration_ms=42.5,
        payload={"tool": "read_file", "path": "/workspace/app.py"},
    )
    check_res = CheckResult(
        run_id="run-1",
        check_index=0,
        passed=True,
        exit_code=0,
        output="ok",
    )
    exec_res = ExecResult(
        exit_code=0, stdout="hello\n", stderr="", truncated=False, duration_ms=10.0
    )

    assert event.type is EventType.TOOL_CALL
    assert check_res.passed is True
    assert exec_res.timed_out is False
