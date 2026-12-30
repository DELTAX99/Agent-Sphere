"""Fresh-container grader and statistical evaluation metrics."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, Field

from agentsphere.eval.checks import run_check
from agentsphere.models import CheckResult, ExecResult, Run, RunStatus, TaskSpec
from agentsphere.sandbox import WORKSPACE_ROOT, Sandbox, pack_directory_to_tar

GRADER_ROOT = "/grader"
_WILSON_Z_95 = 1.959963984540054


class GraderSandbox(Protocol):
    """Minimal Sandbox protocol required by Grader."""

    def start(self) -> None: ...

    def exec(
        self,
        argv: list[str],
        timeout_s: int,
        stdin: bytes | None = None,
    ) -> ExecResult: ...

    def resolve_workspace_path(self, path: str, *, timeout_s: int = 5) -> str: ...

    def load_tar(
        self,
        tar_bytes: bytes,
        *,
        dest: str = WORKSPACE_ROOT,
        timeout_s: int = 30,
    ) -> None: ...

    def destroy(self) -> None: ...


GraderSandboxFactory = Callable[[TaskSpec, str], GraderSandbox]


class Grader:
    """Grades an exported /workspace tar stream inside a fresh locked-down container.

    The host never unpacks the untrusted archive. Hidden checks are copied into /grader
    only after /workspace is loaded into the fresh container.
    """

    def __init__(
        self,
        *,
        docker_runtime: str | None = None,
        sandbox_factory: GraderSandboxFactory | None = None,
    ) -> None:
        self._docker_runtime = docker_runtime
        self._sandbox_factory = sandbox_factory or self._default_sandbox_factory

    def _default_sandbox_factory(self, task: TaskSpec, grader_run_id: str) -> Sandbox:
        return Sandbox(
            image=task.image,
            run_id=grader_run_id,
            runtime=self._docker_runtime,
        )

    def grade(
        self,
        task: TaskSpec,
        workspace_tar: bytes,
        task_dir: Path | None,
        run_id: str,
    ) -> tuple[bool, list[CheckResult]]:
        """Load workspace and hidden checks into a fresh container and execute all checks."""
        grader_run_id = f"{run_id}-grader"
        sandbox = self._sandbox_factory(task, grader_run_id)
        results: list[CheckResult] = []

        try:
            sandbox.start()
            sandbox.load_tar(workspace_tar, dest=WORKSPACE_ROOT, timeout_s=30)

            if task_dir is not None:
                checks_dir = task_dir / "checks"
                if checks_dir.is_dir():
                    checks_tar = pack_directory_to_tar(checks_dir)
                    sandbox.load_tar(checks_tar, dest=GRADER_ROOT, timeout_s=30)

            for idx, check in enumerate(task.checks):
                result = run_check(
                    sandbox,
                    check,
                    run_id=run_id,
                    check_index=idx,
                    timeout_s=task.limits.command_seconds,
                )
                results.append(result)
        finally:
            sandbox.destroy()

        all_passed = bool(results) and all(r.passed for r in results)
        return all_passed, results

    def __call__(
        self,
        task: TaskSpec,
        workspace_tar: bytes,
        task_dir: Path | None,
        run_id: str,
    ) -> tuple[bool, list[CheckResult]]:
        """Allow Grader instances to be passed directly as AgentRunner's grader callback."""
        return self.grade(task, workspace_tar, task_dir, run_id)


def wilson_interval(
    passes: int,
    trials: int,
    *,
    z: float = _WILSON_Z_95,
) -> tuple[float, float]:
    """Compute a 95% Wilson score confidence interval for a binomial pass rate."""
    if trials < 0 or passes < 0 or passes > trials:
        msg = f"Invalid counts for Wilson interval: passes={passes}, trials={trials}"
        raise ValueError(msg)
    if trials == 0:
        return (0.0, 0.0)

    p = passes / trials
    z2 = z * z
    denom = 1.0 + z2 / trials
    center = (p + z2 / (2.0 * trials)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * trials)) / trials)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(sorted_values[low])
    weight = rank - low
    return float(sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight)


class MetricsSummary(BaseModel):
    """Aggregate benchmark metrics for a set of evaluation runs."""

    total_runs: int
    valid_trials: int
    infra_errors: int
    passes: int
    pass_rate: float
    wilson_low: float
    wilson_high: float
    median_duration_s: float
    p95_duration_s: float
    mean_steps: float
    mean_input_tokens: float
    mean_output_tokens: float
    total_cost_usd: float
    cost_per_passed_task: float | None = None
    failure_reasons: dict[str, int] = Field(default_factory=dict)


def summarize_runs(runs: Sequence[Run]) -> MetricsSummary:
    """Compute pass rate (excluding infra_error), Wilson CI, latency, tokens, and cost metrics."""
    total_runs = len(runs)
    infra_runs = [r for r in runs if r.status == RunStatus.INFRA_ERROR]
    valid_runs = [r for r in runs if r.counts_for_pass_rate]
    passes = sum(1 for r in valid_runs if r.passed is True)
    valid_trials = len(valid_runs)
    pass_rate = (passes / valid_trials) if valid_trials > 0 else 0.0
    low, high = wilson_interval(passes, valid_trials)

    durations = sorted(
        (r.ended_at - r.started_at).total_seconds()
        for r in valid_runs
        if r.started_at is not None and r.ended_at is not None
    )
    median_duration = _percentile(durations, 50.0)
    p95_duration = _percentile(durations, 95.0)

    mean_steps = (sum(r.steps for r in valid_runs) / valid_trials) if valid_trials > 0 else 0.0
    mean_in = (sum(r.input_tokens for r in valid_runs) / valid_trials) if valid_trials > 0 else 0.0
    mean_out = (
        (sum(r.output_tokens for r in valid_runs) / valid_trials) if valid_trials > 0 else 0.0
    )
    total_cost = sum(r.cost_usd for r in valid_runs)
    cost_per_pass = (total_cost / passes) if passes > 0 else None

    reasons: Counter[str] = Counter()
    for r in runs:
        if r.status == RunStatus.INFRA_ERROR:
            reasons["infra_error"] += 1
        elif r.passed is False:
            if r.status == RunStatus.COMPLETED:
                reasons["failed_checks"] += 1
            else:
                reasons[r.status.value] += 1

    return MetricsSummary(
        total_runs=total_runs,
        valid_trials=valid_trials,
        infra_errors=len(infra_runs),
        passes=passes,
        pass_rate=pass_rate,
        wilson_low=low,
        wilson_high=high,
        median_duration_s=median_duration,
        p95_duration_s=p95_duration,
        mean_steps=mean_steps,
        mean_input_tokens=mean_in,
        mean_output_tokens=mean_out,
        total_cost_usd=total_cost,
        cost_per_passed_task=cost_per_pass,
        failure_reasons=dict(sorted(reasons.items())),
    )
