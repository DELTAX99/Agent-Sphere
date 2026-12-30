"""Unit tests for SQLite persistence, live event recording, redaction, and crash durability."""

from __future__ import annotations

import sqlite3
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

from agentsphere.agent import AgentRunner, LLMResponse, ScriptedLLM, TokenUsage, ToolCall
from agentsphere.models import (
    AgentConfig,
    CheckResult,
    CommandCheck,
    Event,
    EventType,
    ExecResult,
    Run,
    RunStatus,
    TaskSpec,
)
from agentsphere.store import ResultsStore
from agentsphere.telemetry import REDACTED, EventRecorder, redact_secrets


class _StubSandbox:
    image_digest = "sha256:stub"

    def start(self) -> None:
        pass

    def resolve_workspace_path(self, path: str, *, timeout_s: int = 5) -> str:
        _ = timeout_s
        return path if path.startswith("/workspace") else f"/workspace/{path}"

    def exec(
        self,
        argv: list[str],
        timeout_s: int,
        stdin: bytes | None = None,
    ) -> ExecResult:
        _ = (argv, timeout_s, stdin)
        return ExecResult(exit_code=0, stdout="ok\n", stderr="")

    def load_tar(
        self,
        tar_bytes: bytes,
        *,
        dest: str = "/workspace",
        timeout_s: int = 30,
    ) -> None:
        _ = (tar_bytes, dest, timeout_s)

    def export_workspace(self, *, timeout_s: int = 30) -> bytes:
        _ = timeout_s
        return b""

    def destroy(self) -> None:
        pass


def test_results_store_roundtrip_and_filtering(tmp_path: Path) -> None:
    db_file = tmp_path / "test.db"
    store = ResultsStore(f"sqlite:///{db_file.as_posix()}")
    try:
        started = datetime(2026, 12, 30, 12, 0, 0, tzinfo=UTC)
        run1 = Run(
            id="run-1",
            task_id="fix-bug",
            config_name="baseline",
            trial=1,
            status=RunStatus.COMPLETED,
            passed=True,
            started_at=started,
            ended_at=started + timedelta(seconds=10),
            steps=4,
            input_tokens=500,
            output_tokens=120,
            cost_usd=0.012,
            git_sha="abc1234",
            image_digest="sha256:deadbeef",
        )
        run2 = Run(
            id="run-2",
            task_id="fix-bug",
            config_name="candidate",
            trial=1,
            status=RunStatus.INFRA_ERROR,
            passed=None,
            started_at=started + timedelta(seconds=20),
        )
        store.create_run(run1)
        store.create_run(run2)

        loaded = store.get_run("run-1")
        assert loaded == run1
        assert store.get_run("missing") is None

        assert [r.id for r in store.list_runs(task_id="fix-bug")] == ["run-1", "run-2"]
        assert [r.id for r in store.list_runs(config_name="candidate")] == ["run-2"]
        assert [r.id for r in store.list_runs(status=RunStatus.COMPLETED)] == ["run-1"]

        ev0 = Event(
            run_id="run-1",
            seq=0,
            type=EventType.RUN_STARTED,
            timestamp=started,
            payload={"task_id": "fix-bug"},
        )
        ev1 = Event(
            run_id="run-1",
            seq=1,
            type=EventType.TOOL_CALL,
            timestamp=started + timedelta(seconds=2),
            duration_ms=15.5,
            payload={"tool": "run_command"},
        )
        store.append_event(ev1)
        store.append_event(ev0)
        assert [e.seq for e in store.get_events("run-1")] == [0, 1]

        c0 = CheckResult(run_id="run-1", check_index=0, passed=True, exit_code=0, output="passed")
        store.save_check_result(c0)
        assert store.get_check_results("run-1") == [c0]
    finally:
        store.close()


def test_redact_secrets_masks_api_keys_but_keeps_token_counts() -> None:
    payload = {
        "input_tokens": 1200,
        "output_tokens": 350,
        "max_tokens": 50000,
        "api_key": "custom-secret-value",
        "nested": {
            "anthropic": "Using sk-ant-api03-1234567890abcdef1234567890",
            "openai": "key sk-proj-abcdef1234567890abcdef123456",
            "google": "AIzaSyD-1234567890abcdefghijklmno",
            "github": "ghp_1234567890abcdefghijklmnopqrstuv",
            "header": "Authorization: Bearer super_secret_bearer_token_999",
            "inline": "api_key=my_inline_secret_value",
            "custom": "leaked my-host-only-token in output",
        },
        "list": ["safe", "sk-1234567890abcdefghijklmnop"],
    }

    sanitized = redact_secrets(payload, extra_secrets=("my-host-only-token",))

    assert sanitized["input_tokens"] == 1200
    assert sanitized["output_tokens"] == 350
    assert sanitized["max_tokens"] == 50000
    assert sanitized["api_key"] == REDACTED
    assert "sk-ant-" not in sanitized["nested"]["anthropic"]
    assert "sk-proj-" not in sanitized["nested"]["openai"]
    assert "AIza" not in sanitized["nested"]["google"]
    assert "ghp_" not in sanitized["nested"]["github"]
    assert "super_secret_bearer_token_999" not in sanitized["nested"]["header"]
    assert sanitized["nested"]["header"].startswith("Authorization: Bearer [REDACTED]")
    assert "my_inline_secret_value" not in sanitized["nested"]["inline"]
    assert "my-host-only-token" not in sanitized["nested"]["custom"]
    assert sanitized["list"] == ["safe", REDACTED]


def test_event_recorder_redacts_before_persisting_to_sqlite(tmp_path: Path) -> None:
    db_file = tmp_path / "redacted.db"
    store = ResultsStore(f"sqlite:///{db_file.as_posix()}")
    secret_key = "sk-ant-api03-SUPERSECRETKEY1234567890"
    host_token = "local-api-token-987654321"
    recorder = EventRecorder(store, extra_secrets=(secret_key, host_token), enable_otel=True)

    try:
        run = Run(
            id="run-sec",
            task_id="t1",
            config_name="cfg",
            trial=1,
            status=RunStatus.RUNNING,
            started_at=datetime.now(UTC),
        )
        recorder.on_run_start(run)
        recorder.record(
            Event(
                run_id="run-sec",
                seq=0,
                type=EventType.TOOL_CALL,
                timestamp=datetime.now(UTC),
                payload={"output": f"leaked {secret_key} and {host_token}"},
                error=f"Bearer {host_token}",
            )
        )
        recorder.on_run_finish(
            run.model_copy(update={"status": RunStatus.COMPLETED, "passed": True}),
            [CheckResult(run_id="run-sec", check_index=0, passed=True, output=secret_key)],
        )

        # Verify raw SQLite rows contain zero copies of either secret.
        conn = sqlite3.connect(db_file)
        try:
            raw_events = conn.execute("SELECT payload_json, error FROM events").fetchall()
            raw_checks = conn.execute("SELECT output FROM check_results").fetchall()
        finally:
            conn.close()

        serialized = f"{raw_events} {raw_checks}"
        assert secret_key not in serialized
        assert host_token not in serialized
        assert REDACTED in serialized
    finally:
        store.close()


def test_full_runner_persists_run_and_events_via_recorder(tmp_path: Path) -> None:
    db_file = tmp_path / "runner.db"
    store = ResultsStore(f"sqlite:///{db_file.as_posix()}")
    recorder = EventRecorder(store)

    try:
        task = TaskSpec(
            id="persist-task",
            prompt="Run a command and answer.",
            checks=[CommandCheck(run="echo ok")],
        )
        cfg = AgentConfig(name="baseline", provider="scripted", model="scripted-v1")
        llm = ScriptedLLM(
            [
                LLMResponse(
                    tool_calls=[
                        ToolCall(id="1", name="run_command", arguments={"command": "echo hi"})
                    ],
                    usage=TokenUsage(input_tokens=40, output_tokens=15),
                ),
                LLMResponse(
                    text="All done.",
                    usage=TokenUsage(input_tokens=60, output_tokens=10),
                ),
            ]
        )
        runner = AgentRunner(
            sandbox_factory=lambda _t, _rid: _StubSandbox(),
            on_run_start=recorder.on_run_start,
            on_event=recorder,
            on_run_finish=recorder.on_run_finish,
        )
        outcome = runner.run(task, cfg, llm, run_id="run-full")

        saved_run = store.get_run("run-full")
        assert saved_run is not None
        assert saved_run.status is RunStatus.COMPLETED
        assert saved_run.steps == outcome.run.steps == 2

        saved_events = store.get_events("run-full")
        assert [e.type for e in saved_events] == [
            EventType.RUN_STARTED,
            EventType.LLM_CALL,
            EventType.TOOL_CALL,
            EventType.LLM_CALL,
            EventType.RUN_FINISHED,
        ]
    finally:
        store.close()


def test_killed_run_still_shows_events_up_to_failure(tmp_path: Path) -> None:
    """Prove that a hard-killed process preserves every event written prior to the crash."""
    db_file = tmp_path / "killed.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    crash_script = f"""\
import os
from agentsphere.agent import AgentRunner, LLMResponse, ScriptedLLM, TokenUsage, ToolCall
from agentsphere.models import AgentConfig, CommandCheck, ExecResult, TaskSpec
from agentsphere.store import ResultsStore
from agentsphere.telemetry import EventRecorder

class CrashingLLM(ScriptedLLM):
    def complete(self, messages, tools):
        if len(self.calls) == 1:
            # Simulate an instant SIGKILL / hard process crash mid-run.
            os._exit(137)
        return super().complete(messages, tools)

class StubSandbox:
    image_digest = "sha256:stub"
    def start(self): pass
    def resolve_workspace_path(self, path, *, timeout_s=5): return "/workspace/" + path
    def exec(self, argv, timeout_s, stdin=None): return ExecResult(exit_code=0, stdout="ok")
    def load_tar(self, tar_bytes, *, dest="/workspace", timeout_s=30): pass
    def export_workspace(self, *, timeout_s=30): return b""
    def destroy(self): pass

store = ResultsStore({db_url!r})
recorder = EventRecorder(store)
task = TaskSpec(id="crash-task", prompt="Do work", checks=[CommandCheck(run="true")])
cfg = AgentConfig(name="baseline", provider="scripted", model="scripted-v1")
llm = CrashingLLM([
    LLMResponse(
        tool_calls=[ToolCall(id="1", name="run_command", arguments={{"command": "echo step1"}})],
        usage=TokenUsage(input_tokens=25, output_tokens=10),
    ),
])
runner = AgentRunner(
    sandbox_factory=lambda _t, _rid: StubSandbox(),
    on_run_start=recorder.on_run_start,
    on_event=recorder,
    on_run_finish=recorder.on_run_finish,
)
runner.run(task, cfg, llm, run_id="run-killed")
"""

    proc = subprocess.run(
        [sys.executable, "-c", crash_script],
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 137

    # Re-open the SQLite database in a fresh process/store and inspect the partial trace.
    store = ResultsStore(db_url)
    try:
        run = store.get_run("run-killed")
        assert run is not None
        assert run.status is RunStatus.RUNNING
        assert run.ended_at is None

        events = store.get_events("run-killed")
        assert [e.seq for e in events] == [0, 1, 2]
        assert [e.type for e in events] == [
            EventType.RUN_STARTED,
            EventType.LLM_CALL,
            EventType.TOOL_CALL,
        ]
        assert events[2].payload["tool"] == "run_command"
    finally:
        store.close()
