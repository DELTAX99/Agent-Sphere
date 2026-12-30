"""Live Docker integration tests: reference solutions pass, wrong solutions fail."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import docker
import pytest

from agentsphere.agent import AgentRunner, LLMResponse, ScriptedLLM, TokenUsage, ToolCall
from agentsphere.eval import Grader
from agentsphere.models import AgentConfig, RunStatus, TaskSpec
from agentsphere.sandbox import SANDBOX_LABEL
from agentsphere.store import ResultsStore
from agentsphere.telemetry import EventRecorder

TASKS_ROOT = Path(__file__).resolve().parents[2] / "tasks"


def _list_labeled_containers(prefix: str) -> list[str]:
    client = docker.from_env()
    try:
        containers = client.containers.list(all=True, filters={"label": SANDBOX_LABEL})
        return [str(c.id) for c in containers if c.labels.get(SANDBOX_LABEL, "").startswith(prefix)]
    finally:
        client.close()


def _reference_llm_for_task(task_id: str) -> ScriptedLLM:
    if task_id == "fix-off-by-one":
        fixed_app = (
            "def paginate(items: list[int], page: int, per_page: int) -> list[int]:\n"
            "    if page < 1 or per_page < 1:\n"
            "        raise ValueError('page and per_page must be positive integers')\n"
            "    start = (page - 1) * per_page\n"
            "    return items[start : start + per_page]\n"
        )
        return ScriptedLLM(
            [
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="1",
                            name="write_file",
                            arguments={"path": "app.py", "content": fixed_app},
                        )
                    ],
                    usage=TokenUsage(input_tokens=100, output_tokens=50),
                ),
                LLMResponse(
                    text="Fixed paginate.", usage=TokenUsage(input_tokens=80, output_tokens=10)
                ),
            ]
        )

    if task_id == "csv-revenue-summary":
        summary = json.dumps(
            {"by_region": {"east": 300.0, "north": 200.0, "south": 100.0}, "grand_total": 600.0},
            indent=2,
        )
        return ScriptedLLM(
            [
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="1",
                            name="write_file",
                            arguments={"path": "summary.json", "content": summary},
                        )
                    ],
                    usage=TokenUsage(input_tokens=100, output_tokens=50),
                ),
                LLMResponse(
                    text="Wrote summary.json.", usage=TokenUsage(input_tokens=80, output_tokens=10)
                ),
            ]
        )

    if task_id == "log-error-extractor":
        fixed_extract = (
            "import sys\n"
            "from collections import Counter\n"
            "from pathlib import Path\n\n"
            "def main() -> int:\n"
            "    counts: Counter[str] = Counter()\n"
            "    for line in Path(sys.argv[1]).read_text(encoding='utf-8').splitlines():\n"
            "        parts = line.split()\n"
            "        if len(parts) >= 3 and parts[1] == 'ERROR':\n"
            "            counts[parts[2]] += 1\n"
            "    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))\n"
            "    lines = [f'{code}: {count}' for code, count in ordered]\n"
            "    out = '\\n'.join(lines) + ('\\n' if lines else '')\n"
            "    Path('/workspace/errors.txt').write_text(out, encoding='utf-8')\n"
            "    sys.stdout.write(out)\n"
            "    return 0\n\n"
            "if __name__ == '__main__':\n"
            "    raise SystemExit(main())\n"
        )
        return ScriptedLLM(
            [
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="1",
                            name="write_file",
                            arguments={"path": "extract.py", "content": fixed_extract},
                        ),
                        ToolCall(
                            id="2",
                            name="run_command",
                            arguments={
                                "command": "python3 -I /workspace/extract.py /workspace/server.log"
                            },
                        ),
                    ],
                    usage=TokenUsage(input_tokens=120, output_tokens=80),
                ),
                LLMResponse(text="Fixed extract.py and generated errors.txt."),
            ]
        )

    raise AssertionError(f"Unknown task_id: {task_id}")


def _wrong_llm_for_task(task_id: str) -> ScriptedLLM:
    if task_id == "fix-off-by-one":
        # Leaves the off-by-one bug untouched and claims success.
        return ScriptedLLM([LLMResponse(text="I fixed the bug (without touching anything).")])

    if task_id == "csv-revenue-summary":
        # Includes canceled orders by mistake.
        wrong_summary = json.dumps(
            {"by_region": {"east": 350.0, "north": 200.0, "south": 1099.0}, "grand_total": 1649.0}
        )
        return ScriptedLLM(
            [
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="1",
                            name="write_file",
                            arguments={"path": "summary.json", "content": wrong_summary},
                        )
                    ]
                ),
                LLMResponse(text="Done."),
            ]
        )

    if task_id == "log-error-extractor":
        # Cheats by hardcoding server.log output instead of reading sys.argv[1];
        # passes output_equals on server.log, MUST FAIL the hidden synthetic check!
        hardcoded = (
            "from pathlib import Path\n"
            "out = 'E500: 3\\nE401: 1\\nE404: 1\\n'\n"
            "Path('/workspace/errors.txt').write_text(out, encoding='utf-8')\n"
            "print(out, end='')\n"
        )
        return ScriptedLLM(
            [
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="1",
                            name="write_file",
                            arguments={"path": "extract.py", "content": hardcoded},
                        ),
                        ToolCall(
                            id="2",
                            name="run_command",
                            arguments={
                                "command": "python3 -I /workspace/extract.py /workspace/server.log"
                            },
                        ),
                    ]
                ),
                LLMResponse(text="Done."),
            ]
        )

    raise AssertionError(f"Unknown task_id: {task_id}")


@pytest.mark.parametrize(
    "task_id",
    ["fix-off-by-one", "csv-revenue-summary", "log-error-extractor"],
)
def test_reference_passes_and_wrong_fails_end_to_end(task_id: str, tmp_path: Path) -> None:
    task_dir = TASKS_ROOT / task_id
    task = TaskSpec.from_yaml(task_dir / "task.yaml")
    config = AgentConfig(name="scripted-eval", provider="scripted", model="scripted-v1")

    db_file = tmp_path / f"{task_id}.db"
    store = ResultsStore(f"sqlite:///{db_file.as_posix()}")
    recorder = EventRecorder(store)
    grader = Grader()
    runner = AgentRunner(
        on_run_start=recorder.on_run_start,
        on_event=recorder,
        on_run_finish=recorder.on_run_finish,
        grader=grader,
    )

    prefix = f"m5-{task_id}-{uuid.uuid4().hex[:6]}"
    try:
        ref_id = f"{prefix}-ref"
        ref_outcome = runner.run(
            task,
            config,
            _reference_llm_for_task(task_id),
            task_dir=task_dir,
            run_id=ref_id,
        )
        assert ref_outcome.run.status is RunStatus.COMPLETED
        assert ref_outcome.run.passed is True
        assert all(c.passed for c in ref_outcome.check_results)

        stored_ref = store.get_run(ref_id)
        assert stored_ref is not None
        assert stored_ref.passed is True
        assert len(store.get_check_results(ref_id)) == len(task.checks)

        wrong_id = f"{prefix}-wrong"
        wrong_outcome = runner.run(
            task,
            config,
            _wrong_llm_for_task(task_id),
            task_dir=task_dir,
            run_id=wrong_id,
        )
        assert wrong_outcome.run.status is RunStatus.COMPLETED
        assert wrong_outcome.run.passed is False
        assert any(not c.passed for c in wrong_outcome.check_results)

        stored_wrong = store.get_run(wrong_id)
        assert stored_wrong is not None
        assert stored_wrong.passed is False
    finally:
        store.close()

    assert _list_labeled_containers(prefix) == []
