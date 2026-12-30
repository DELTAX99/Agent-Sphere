"""Live end-to-end test executing a real LLM run with tokens, cost, grading, and SQLite trace."""

from __future__ import annotations

import uuid
from pathlib import Path

import docker
import pytest

from agentsphere.agent import AgentRunner, create_llm_client
from agentsphere.config import get_settings
from agentsphere.eval import Grader
from agentsphere.models import AgentConfig, RunStatus, TaskSpec
from agentsphere.sandbox import SANDBOX_LABEL
from agentsphere.store import ResultsStore
from agentsphere.telemetry import EventRecorder

REPO_ROOT = Path(__file__).resolve().parents[2]


def _has_real_api_key() -> bool:
    settings = get_settings()
    if settings.llm_api_key is None:
        return False
    val = settings.llm_api_key.get_secret_value().strip()
    return bool(val) and not val.startswith("PASTE_") and val != "your-api-key-here"


def _list_labeled_containers(prefix: str) -> list[str]:
    client = docker.from_env()
    try:
        containers = client.containers.list(all=True, filters={"label": SANDBOX_LABEL})
        return [str(c.id) for c in containers if c.labels.get(SANDBOX_LABEL, "").startswith(prefix)]
    finally:
        client.close()


@pytest.mark.skipif(not _has_real_api_key(), reason="AGENTSPHERE_LLM_API_KEY not configured")
def test_real_gemini_run_completes_with_tokens_cost_and_grade(tmp_path: Path) -> None:
    settings = get_settings()
    assert settings.llm_api_key is not None

    task_dir = REPO_ROOT / "tasks" / "fix-off-by-one"
    task = TaskSpec.from_yaml(task_dir / "task.yaml")
    config = AgentConfig.from_yaml(REPO_ROOT / "configs" / "gemini-baseline.yaml")
    llm = create_llm_client(config, settings)

    db_file = tmp_path / "real_run.db"
    store = ResultsStore(f"sqlite:///{db_file.as_posix()}")
    recorder = EventRecorder(
        store,
        extra_secrets=(settings.llm_api_key.get_secret_value(),),
    )
    runner = AgentRunner(
        docker_runtime=settings.docker_runtime,
        on_run_start=recorder.on_run_start,
        on_event=recorder,
        on_run_finish=recorder.on_run_finish,
        grader=Grader(docker_runtime=settings.docker_runtime),
    )

    run_id = f"m6-real-{uuid.uuid4().hex[:8]}"
    try:
        outcome = runner.run(task, config, llm, task_dir=task_dir, run_id=run_id)
        saved = store.get_run(run_id)
        events = store.get_events(run_id)
        checks = store.get_check_results(run_id)

        assert saved is not None
        assert outcome.run.status is RunStatus.COMPLETED
        assert outcome.run.passed is True
        assert saved.steps >= 1
        assert saved.input_tokens > 0
        assert saved.output_tokens > 0
        assert saved.cost_usd > 0.0
        assert len(checks) == len(task.checks)
        assert all(c.passed for c in checks)
        assert len(events) >= 4
        print(
            f"\n[LIVE GEMINI RUN] run_id={saved.id} model={config.model} "
            f"status={saved.status.value} passed={saved.passed} "
            f"steps={saved.steps} in_tok={saved.input_tokens} "
            f"out_tok={saved.output_tokens} cost_usd=${saved.cost_usd:.6f}"
        )
    finally:
        store.close()

    assert _list_labeled_containers(run_id) == []
