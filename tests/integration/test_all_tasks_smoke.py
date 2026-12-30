"""Live Docker smoke test: every unmodified task starter must fail grading."""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest

from agentsphere.eval import Grader
from agentsphere.models import TaskSpec
from agentsphere.sandbox import pack_directory_to_tar

TASKS_ROOT = Path(__file__).resolve().parents[2] / "tasks"
ALL_TASK_IDS = sorted(p.parent.name for p in TASKS_ROOT.glob("*/task.yaml"))


@pytest.mark.parametrize("task_id", ALL_TASK_IDS)
def test_unmodified_starter_fails_grader(task_id: str) -> None:
    task_dir = TASKS_ROOT / task_id
    task = TaskSpec.from_yaml(task_dir / "task.yaml")
    starter_tar = pack_directory_to_tar(task_dir / task.files)

    grader = Grader()
    passed, results = grader.grade(
        task,
        starter_tar,
        task_dir,
        run_id=f"smoke-{task_id}-{uuid.uuid4().hex[:6]}",
    )

    assert passed is False
    assert any(not r.passed for r in results)
