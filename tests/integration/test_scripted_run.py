"""Live Docker integration test: scripted agent solves a toy buggy task with no API key."""

from __future__ import annotations

import io
import tarfile
import uuid
from pathlib import Path

import docker

from agentsphere.agent import AgentRunner, LLMResponse, ScriptedLLM, TokenUsage, ToolCall
from agentsphere.models import AgentConfig, CommandCheck, RunStatus, TaskLimits, TaskSpec
from agentsphere.sandbox import SANDBOX_LABEL


def _list_labeled_containers(run_id: str) -> list[str]:
    client = docker.from_env()
    try:
        containers = client.containers.list(
            all=True,
            filters={"label": f"{SANDBOX_LABEL}={run_id}"},
        )
        return [str(c.id) for c in containers]
    finally:
        client.close()


def test_scripted_agent_solves_toy_bug_in_live_sandbox(tmp_path: Path) -> None:
    # Build a toy task directory with a buggy off-by-one function and failing test.
    files_dir = tmp_path / "files"
    files_dir.mkdir()
    (files_dir / "math_util.py").write_text(
        "def inclusive_sum(n: int) -> int:\n    return sum(range(n))  # BUG: off-by-one\n",
        encoding="utf-8",
    )
    (files_dir / "test_math_util.py").write_text(
        "from math_util import inclusive_sum\n\n"
        "def test_inclusive_sum() -> None:\n"
        "    assert inclusive_sum(5) == 15\n",
        encoding="utf-8",
    )

    task = TaskSpec(
        id="toy-off-by-one",
        prompt="The tests in /workspace fail. Fix the off-by-one bug in math_util.py.",
        image="agentsphere-sandbox:py312",
        files="files/",
        limits=TaskLimits(max_steps=10, wall_seconds=60, command_seconds=15, max_tokens=20_000),
        checks=[CommandCheck(run="pytest -q /workspace/test_math_util.py")],
    )
    config = AgentConfig(
        name="scripted-toy",
        provider="scripted",
        model="scripted-v1",
        system_prompt="Fix bugs in /workspace using the provided tools.",
    )

    llm = ScriptedLLM(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(id="1", name="list_files", arguments={"path": "/workspace"}),
                    ToolCall(id="2", name="read_file", arguments={"path": "math_util.py"}),
                    ToolCall(id="3", name="run_command", arguments={"command": "pytest -q"}),
                ],
                usage=TokenUsage(input_tokens=120, output_tokens=45),
            ),
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="4",
                        name="write_file",
                        arguments={
                            "path": "math_util.py",
                            "content": (
                                "def inclusive_sum(n: int) -> int:\n    return sum(range(n + 1))\n"
                            ),
                        },
                    ),
                    ToolCall(id="5", name="run_command", arguments={"command": "pytest -q"}),
                ],
                usage=TokenUsage(input_tokens=200, output_tokens=60),
            ),
            LLMResponse(
                text="Fixed the off-by-one bug in math_util.py; pytest now passes.",
                usage=TokenUsage(input_tokens=240, output_tokens=25),
            ),
        ]
    )

    run_id = f"m3-toy-{uuid.uuid4().hex[:8]}"
    runner = AgentRunner()
    outcome = runner.run(task, config, llm, task_dir=tmp_path, run_id=run_id)

    assert outcome.run.status is RunStatus.COMPLETED
    assert outcome.run.steps == 3
    assert outcome.run.input_tokens == 560
    assert outcome.run.output_tokens == 130
    assert "pytest now passes" in outcome.final_answer

    # Verify the tool transcript shows pytest failing before the fix and passing after.
    tool_msgs = [m for m in outcome.messages if m.role == "tool"]
    assert '"exit_code": 1' in tool_msgs[2].content
    assert '"exit_code": 0' in tool_msgs[4].content

    # Verify exported workspace tar contains the fixed file.
    assert outcome.workspace_tar is not None
    with tarfile.open(fileobj=io.BytesIO(outcome.workspace_tar), mode="r:*") as tar:
        fixed = tar.extractfile("math_util.py")
        assert fixed is not None
        assert "range(n + 1)" in fixed.read().decode("utf-8")

    # Verify zero containers remain.
    assert _list_labeled_containers(run_id) == []
