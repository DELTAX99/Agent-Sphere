"""Unit tests for check logic, Grader container lifecycle, Wilson CI, and run metrics."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from agentsphere.eval import Grader, run_check, summarize_runs, wilson_interval
from agentsphere.models import (
    CommandCheck,
    ExecResult,
    FileContainsCheck,
    FileExistsCheck,
    OutputEqualsCheck,
    Run,
    RunStatus,
    TaskSpec,
)
from agentsphere.sandbox import PathEscapeError


class _FakeGraderSandbox:
    def __init__(self, responses: list[ExecResult] | None = None) -> None:
        self.events: list[str] = []
        self.responses = list(responses or [])
        self.fail_resolve: Exception | None = None

    def start(self) -> None:
        self.events.append("start")

    def resolve_workspace_path(self, path: str, *, timeout_s: int = 5) -> str:
        _ = timeout_s
        if self.fail_resolve is not None:
            raise self.fail_resolve
        return path

    def exec(
        self,
        argv: list[str],
        timeout_s: int,
        stdin: bytes | None = None,
    ) -> ExecResult:
        _ = (argv, timeout_s, stdin)
        self.events.append("exec")
        if self.responses:
            return self.responses.pop(0)
        return ExecResult(exit_code=0, stdout="ok\n")

    def load_tar(
        self,
        tar_bytes: bytes,
        *,
        dest: str = "/workspace",
        timeout_s: int = 30,
    ) -> None:
        _ = (tar_bytes, timeout_s)
        self.events.append(f"load_tar:{dest}")

    def destroy(self) -> None:
        self.events.append("destroy")


def test_run_check_covers_all_four_check_types_and_path_escapes() -> None:
    sb = _FakeGraderSandbox(
        [
            ExecResult(exit_code=0, stdout="ok\n"),
            ExecResult(exit_code=1, stdout="fail\n"),
            ExecResult(exit_code=0, stdout=""),
            ExecResult(exit_code=0, stdout=""),
            ExecResult(exit_code=0, stdout="  42 \n"),
            ExecResult(exit_code=0, stdout="99\n"),
        ]
    )

    c_ok = run_check(sb, CommandCheck(run="true"), run_id="r1", check_index=0)
    c_fail = run_check(sb, CommandCheck(run="false"), run_id="r1", check_index=1)
    f_ok = run_check(sb, FileExistsCheck(path="/workspace/a.txt"), run_id="r1", check_index=2)
    fc_ok = run_check(
        sb,
        FileContainsCheck(path="/workspace/a.txt", text="hello"),
        run_id="r1",
        check_index=3,
    )
    o_ok = run_check(
        sb,
        OutputEqualsCheck(run="echo 42", expected="42", strip=True),
        run_id="r1",
        check_index=4,
    )
    o_fail = run_check(
        sb,
        OutputEqualsCheck(run="echo 99", expected="42", strip=True),
        run_id="r1",
        check_index=5,
    )

    assert c_ok.passed is True
    assert c_fail.passed is False
    assert f_ok.passed is True
    assert fc_ok.passed is True
    assert o_ok.passed is True
    assert o_fail.passed is False
    assert "Output mismatch" in o_fail.output

    # Path escape on file checks fails cleanly without crashing.
    sb.fail_resolve = PathEscapeError("Path resolves outside /workspace")
    esc_exists = run_check(sb, FileExistsCheck(path="/etc/passwd"), run_id="r1", check_index=6)
    esc_contains = run_check(
        sb,
        FileContainsCheck(path="/etc/passwd", text="root"),
        run_id="r1",
        check_index=7,
    )
    assert esc_exists.passed is False
    assert "outside /workspace" in esc_exists.output
    assert esc_contains.passed is False


def test_grader_loads_workspace_before_checks_and_always_destroys(tmp_path: Path) -> None:
    checks_dir = tmp_path / "checks"
    checks_dir.mkdir()
    (checks_dir / "check.py").write_text("print('ok')\n", encoding="utf-8")

    sb = _FakeGraderSandbox([ExecResult(exit_code=0, stdout="ok\n")])
    task = TaskSpec(
        id="t1",
        prompt="Solve",
        checks=[CommandCheck(run="python -I /grader/check.py")],
    )
    grader = Grader(sandbox_factory=lambda _t, _rid: sb)
    passed, results = grader.grade(task, b"tar-bytes", tmp_path, "run-1")

    assert passed is True
    assert len(results) == 1
    assert sb.events == [
        "start",
        "load_tar:/workspace",
        "load_tar:/grader",
        "exec",
        "destroy",
    ]


def test_wilson_interval_and_summarize_runs_exclude_infra_errors() -> None:
    assert wilson_interval(0, 0) == (0.0, 0.0)
    low, high = wilson_interval(4, 5)
    assert 0.35 < low < 0.40
    assert 0.95 < high < 0.99

    with pytest.raises(ValueError):
        wilson_interval(6, 5)

    t0 = datetime(2026, 12, 30, 12, 0, 0, tzinfo=UTC)
    runs = [
        Run(
            id="r1",
            task_id="t1",
            config_name="a",
            trial=1,
            status=RunStatus.COMPLETED,
            passed=True,
            started_at=t0,
            ended_at=t0 + timedelta(seconds=10),
            steps=4,
            input_tokens=100,
            output_tokens=50,
            cost_usd=0.02,
        ),
        Run(
            id="r2",
            task_id="t1",
            config_name="a",
            trial=2,
            status=RunStatus.COMPLETED,
            passed=True,
            started_at=t0,
            ended_at=t0 + timedelta(seconds=20),
            steps=6,
            input_tokens=200,
            output_tokens=100,
            cost_usd=0.04,
        ),
        Run(
            id="r3",
            task_id="t1",
            config_name="a",
            trial=3,
            status=RunStatus.STEP_LIMIT,
            passed=False,
            started_at=t0,
            ended_at=t0 + timedelta(seconds=30),
            steps=15,
            input_tokens=300,
            output_tokens=150,
            cost_usd=0.06,
        ),
        Run(
            id="r4",
            task_id="t1",
            config_name="a",
            trial=4,
            status=RunStatus.COMPLETED,
            passed=False,
            started_at=t0,
            ended_at=t0 + timedelta(seconds=40),
            steps=5,
            input_tokens=100,
            output_tokens=50,
            cost_usd=0.02,
        ),
        Run(
            id="r5",
            task_id="t1",
            config_name="a",
            trial=5,
            status=RunStatus.INFRA_ERROR,
            passed=None,
            started_at=t0,
            ended_at=t0 + timedelta(seconds=1),
        ),
    ]

    summary = summarize_runs(runs)
    assert summary.total_runs == 5
    assert summary.valid_trials == 4
    assert summary.infra_errors == 1
    assert summary.passes == 2
    assert summary.pass_rate == pytest.approx(0.5)
    assert summary.median_duration_s == pytest.approx(25.0)
    assert summary.p95_duration_s == pytest.approx(38.5)
    assert summary.mean_steps == pytest.approx(7.5)
    assert summary.total_cost_usd == pytest.approx(0.14)
    assert summary.cost_per_passed_task == pytest.approx(0.07)
    assert summary.failure_reasons == {
        "failed_checks": 1,
        "infra_error": 1,
        "step_limit": 1,
    }
