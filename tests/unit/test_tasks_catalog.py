"""Unit tests validating the full 15-task benchmark catalog."""

from __future__ import annotations

from pathlib import Path

from agentsphere.models import TaskSpec

TASKS_ROOT = Path(__file__).resolve().parents[2] / "tasks"


def test_catalog_contains_15_valid_tasks_with_files_and_checks() -> None:
    task_yamls = sorted(TASKS_ROOT.glob("*/task.yaml"))
    assert len(task_yamls) == 15

    seen_ids: set[str] = set()
    for yaml_path in task_yamls:
        task_dir = yaml_path.parent
        task = TaskSpec.from_yaml(yaml_path)
        assert task.id == task_dir.name
        assert task.id not in seen_ids
        seen_ids.add(task.id)
        assert (task_dir / task.files).is_dir()
        assert (task_dir / "checks" / "check.py").is_file()
        assert len(task.checks) >= 2
