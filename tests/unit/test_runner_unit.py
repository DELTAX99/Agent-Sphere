"""Unit tests for AgentRunner, ScriptedLLM, and step/token/time/error limits (no Docker)."""

from __future__ import annotations

import json

from agentsphere.agent import (
    AgentRunner,
    LLMError,
    LLMResponse,
    ScriptedLLM,
    TokenUsage,
    ToolCall,
)
from agentsphere.models import (
    AgentConfig,
    CommandCheck,
    Event,
    EventType,
    ExecResult,
    RunStatus,
    TaskLimits,
    TaskSpec,
)
from agentsphere.sandbox import PathEscapeError, SandboxError


class _MemorySandbox:
    """In-memory fake Sandbox implementing RunnerSandbox without Docker."""

    def __init__(self, *, fail_start: bool = False) -> None:
        self.started = False
        self.destroyed = False
        self.fail_start = fail_start
        self.files: dict[str, bytes] = {}
        self.loaded_tars: list[bytes] = []
        self._image_digest = "sha256:fake-digest"

    @property
    def image_digest(self) -> str | None:
        return self._image_digest

    def start(self) -> None:
        if self.fail_start:
            raise SandboxError("docker daemon refused start")
        self.started = True

    def resolve_workspace_path(self, path: str, *, timeout_s: int = 5) -> str:
        _ = timeout_s
        if ".." in path or (path.startswith("/") and not path.startswith("/workspace")):
            raise PathEscapeError(f"Path {path!r} resolves outside /workspace")
        return path if path.startswith("/workspace") else f"/workspace/{path}"

    def exec(
        self,
        argv: list[str],
        timeout_s: int,
        stdin: bytes | None = None,
    ) -> ExecResult:
        _ = timeout_s
        if argv[:2] == ["sh", "-c"]:
            cmd = argv[2]
            return ExecResult(exit_code=0, stdout=f"ran:{cmd}\n", stderr="")
        if len(argv) >= 5 and argv[0] == "python3":
            script = argv[3]
            if "sys.stdin.buffer.read()" in script:
                target = argv[5]
                data = stdin or b""
                self.files[target] = data
                return ExecResult(exit_code=0, stdout=str(len(data)))
            if "os.scandir" in script:
                entries = [
                    {"name": k.removeprefix("/workspace/"), "type": "file", "size": len(v)}
                    for k, v in sorted(self.files.items())
                ]
                return ExecResult(exit_code=0, stdout=json.dumps(entries))
            if "f.read(limit + 1)" in script:
                target = argv[4]
                if target not in self.files:
                    return ExecResult(exit_code=2, stderr=f"File not found: {target}")
                return ExecResult(exit_code=0, stdout=self.files[target].decode("utf-8"))
        return ExecResult(exit_code=0, stdout="")

    def load_tar(
        self,
        tar_bytes: bytes,
        *,
        dest: str = "/workspace",
        timeout_s: int = 30,
    ) -> None:
        _ = (dest, timeout_s)
        self.loaded_tars.append(tar_bytes)

    def export_workspace(self, *, timeout_s: int = 30) -> bytes:
        _ = timeout_s
        return b"fake-tar-bytes"

    def destroy(self) -> None:
        self.destroyed = True


def _sample_task(**limit_overrides: int) -> TaskSpec:
    return TaskSpec(
        id="toy-task",
        prompt="Create hello.txt and verify it.",
        limits=TaskLimits(**limit_overrides),
        checks=[CommandCheck(run="python -I /grader/check.py")],
    )


def _sample_config() -> AgentConfig:
    return AgentConfig(
        name="scripted-baseline",
        provider="scripted",
        model="scripted-v1",
        system_prompt="You are a careful coding agent.",
    )


def test_scripted_agent_completes_multi_step_task_and_recovers_from_tool_error() -> None:
    sb = _MemorySandbox()
    live_events: list[Event] = []
    llm = ScriptedLLM(
        [
            # Turn 1: tries an illegal path escape -> gets readable MCP error.
            LLMResponse(
                tool_calls=[
                    ToolCall(id="tc-1", name="read_file", arguments={"path": "/etc/passwd"})
                ],
                usage=TokenUsage(input_tokens=50, output_tokens=20),
            ),
            # Turn 2: recovers, writes hello.txt and reads it back.
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="tc-2",
                        name="write_file",
                        arguments={"path": "hello.txt", "content": "world"},
                    ),
                    ToolCall(id="tc-3", name="read_file", arguments={"path": "hello.txt"}),
                ],
                usage=TokenUsage(input_tokens=80, output_tokens=30),
            ),
            # Turn 3: final answer.
            LLMResponse(
                text="Created hello.txt successfully.",
                usage=TokenUsage(input_tokens=100, output_tokens=15),
                cost_usd=0.002,
            ),
        ]
    )

    runner = AgentRunner(
        sandbox_factory=lambda _t, _rid: sb,
        on_event=live_events.append,
    )
    outcome = runner.run(_sample_task(), _sample_config(), llm, run_id="run-ok")

    assert outcome.run.status is RunStatus.COMPLETED
    assert outcome.run.steps == 3
    assert outcome.run.input_tokens == 230
    assert outcome.run.output_tokens == 65
    assert outcome.run.cost_usd == 0.002
    assert outcome.run.image_digest == "sha256:fake-digest"
    assert outcome.final_answer == "Created hello.txt successfully."
    assert outcome.workspace_tar == b"fake-tar-bytes"
    assert sb.started is True
    assert sb.destroyed is True
    assert sb.files["/workspace/hello.txt"] == b"world"

    # First tool message recorded the recoverable error.
    tool_msgs = [m for m in outcome.messages if m.role == "tool"]
    assert tool_msgs[0].is_error is True
    assert "outside /workspace" in tool_msgs[0].content
    assert tool_msgs[1].is_error is False
    assert '"bytes_written": 5' in tool_msgs[1].content
    assert '"content": "world"' in tool_msgs[2].content

    # Live callback received sequential events starting with RUN_STARTED and ending RUN_FINISHED.
    assert [e.seq for e in live_events] == list(range(len(live_events)))
    assert live_events[0].type is EventType.RUN_STARTED
    assert live_events[-1].type is EventType.RUN_FINISHED


def test_step_limit_stops_loop_and_destroys_sandbox() -> None:
    sb = _MemorySandbox()
    llm = ScriptedLLM(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(id=f"tc-{i}", name="run_command", arguments={"command": "echo hi"})
                ],
                usage=TokenUsage(input_tokens=10, output_tokens=5),
            )
            for i in range(5)
        ]
    )

    runner = AgentRunner(sandbox_factory=lambda _t, _rid: sb)
    outcome = runner.run(_sample_task(max_steps=2), _sample_config(), llm)

    assert outcome.run.status is RunStatus.STEP_LIMIT
    assert outcome.run.steps == 2
    assert sb.destroyed is True
    assert any(
        e.type is EventType.LIMIT_HIT and e.payload.get("limit") == "max_steps"
        for e in outcome.events
    )


def test_token_limit_stops_loop_when_budget_exceeded() -> None:
    sb = _MemorySandbox()
    llm = ScriptedLLM(
        [
            LLMResponse(
                tool_calls=[ToolCall(id="tc-1", name="list_files", arguments={})],
                usage=TokenUsage(input_tokens=70, output_tokens=50),
            ),
            LLMResponse(text="Should never be called"),
        ]
    )

    runner = AgentRunner(sandbox_factory=lambda _t, _rid: sb)
    outcome = runner.run(_sample_task(max_tokens=100), _sample_config(), llm)

    assert outcome.run.status is RunStatus.TOKEN_LIMIT
    assert outcome.run.steps == 1
    assert len(llm.calls) == 1
    assert sb.destroyed is True
    assert any(
        e.type is EventType.LIMIT_HIT and e.payload.get("limit") == "max_tokens"
        for e in outcome.events
    )


def test_wall_time_limit_interrupts_slow_llm_call() -> None:
    sb = _MemorySandbox()
    llm = ScriptedLLM([LLMResponse(text="too late")], delay_s=3.0)

    runner = AgentRunner(sandbox_factory=lambda _t, _rid: sb)
    outcome = runner.run(_sample_task(wall_seconds=1), _sample_config(), llm)

    assert outcome.run.status is RunStatus.TIMEOUT
    assert outcome.run.steps == 0
    assert sb.destroyed is True
    assert any(
        e.type is EventType.LIMIT_HIT and e.payload.get("limit") == "wall_seconds"
        for e in outcome.events
    )


def test_llm_error_marks_agent_error_and_sandbox_failure_marks_infra_error() -> None:
    sb_ok = _MemorySandbox()
    llm_fail = ScriptedLLM([LLMError("malformed provider response")])
    runner_ok = AgentRunner(sandbox_factory=lambda _t, _rid: sb_ok)
    agent_err = runner_ok.run(_sample_task(), _sample_config(), llm_fail)

    assert agent_err.run.status is RunStatus.AGENT_ERROR
    assert sb_ok.destroyed is True

    sb_bad = _MemorySandbox(fail_start=True)
    runner_bad = AgentRunner(sandbox_factory=lambda _t, _rid: sb_bad)
    infra_err = runner_bad.run(_sample_task(), _sample_config(), ScriptedLLM([]))

    assert infra_err.run.status is RunStatus.INFRA_ERROR
    assert infra_err.run.passed is None
    assert infra_err.run.counts_for_pass_rate is False
    assert sb_bad.destroyed is True
