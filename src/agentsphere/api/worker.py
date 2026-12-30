"""Bounded worker pool for executing queued AgentSphere evaluation runs."""

from __future__ import annotations

import subprocess
import threading
import uuid
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from agentsphere.agent import (
    AgentRunner,
    GraderCallback,
    LLMClient,
    RunOutcome,
    SandboxFactory,
    create_llm_client,
)
from agentsphere.config import Settings
from agentsphere.eval import Grader
from agentsphere.models import AgentConfig, Event, EventType, Run, RunStatus, TaskSpec
from agentsphere.store import ResultsStore
from agentsphere.telemetry import EventRecorder

LLMFactory = Callable[[AgentConfig, Settings], LLMClient]


def current_git_sha() -> str | None:
    """Return the current repository short git SHA, or None if unavailable."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except OSError:
        return None
    sha = proc.stdout.strip()
    return sha if proc.returncode == 0 and sha else None


def resolve_task_dir(task_ref: str, tasks_dir: Path) -> Path:
    """Resolve a task ID or path into a validated directory containing task.yaml."""
    candidate = Path(task_ref)
    if candidate.is_file() and candidate.name == "task.yaml":
        return candidate.parent
    if candidate.is_dir() and (candidate / "task.yaml").is_file():
        return candidate

    if "/" in task_ref or "\\" in task_ref or ".." in task_ref:
        msg = f"Invalid task reference: {task_ref!r}"
        raise FileNotFoundError(msg)

    by_id = tasks_dir / task_ref
    if by_id.is_dir() and (by_id / "task.yaml").is_file():
        return by_id

    msg = f"Task {task_ref!r} not found under {tasks_dir}"
    raise FileNotFoundError(msg)


def resolve_config_path(config_ref: str, configs_dir: Path) -> Path:
    """Resolve a config path or name into a YAML file."""
    candidate = Path(config_ref)
    if candidate.is_file():
        return candidate

    if "/" in config_ref or "\\" in config_ref or ".." in config_ref:
        msg = f"Config file not found: {config_ref!r}"
        raise FileNotFoundError(msg)

    for suffix in ("", ".yaml", ".yml"):
        by_name = configs_dir / f"{config_ref}{suffix}"
        if by_name.is_file():
            return by_name

    msg = f"Config {config_ref!r} not found under {configs_dir}"
    raise FileNotFoundError(msg)


def _extract_host_secrets(settings: Settings) -> tuple[str, ...]:
    secrets: list[str] = []
    if settings.llm_api_key is not None:
        secrets.append(settings.llm_api_key.get_secret_value())
    if settings.api_token is not None:
        secrets.append(settings.api_token.get_secret_value())
    return tuple(secrets)


class RunPool:
    """Thread-pool executor running queued AgentSphere jobs with bounded concurrency."""

    def __init__(
        self,
        *,
        store: ResultsStore,
        settings: Settings,
        concurrency: int | None = None,
        llm_factory: LLMFactory | None = None,
        sandbox_factory: SandboxFactory | None = None,
        grader: GraderCallback | None = None,
    ) -> None:
        max_workers = concurrency if concurrency is not None else settings.worker_concurrency
        if max_workers < 1:
            msg = "concurrency must be at least 1"
            raise ValueError(msg)

        self.concurrency = max_workers
        self._store = store
        self._settings = settings
        self._llm_factory: LLMFactory = llm_factory or create_llm_client
        self._sandbox_factory = sandbox_factory
        self._grader: GraderCallback = grader or Grader(docker_runtime=settings.docker_runtime)
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="agentsphere-worker",
        )
        self._lock = threading.Lock()
        self._futures: dict[str, Future[RunOutcome | None]] = {}
        self._git_sha = current_git_sha()

    def submit_trials(
        self,
        *,
        task_dir: Path,
        config: AgentConfig,
        trials: int = 1,
    ) -> list[str]:
        """Persist queued Run records immediately and dispatch them to the worker pool."""
        if trials < 1:
            msg = "trials must be at least 1"
            raise ValueError(msg)

        task = TaskSpec.from_yaml(task_dir / "task.yaml")
        run_ids: list[str] = []

        for trial_idx in range(1, trials + 1):
            run_id = f"{task.id}-{config.name}-t{trial_idx}-{uuid.uuid4().hex[:8]}"
            queued_run = Run(
                id=run_id,
                task_id=task.id,
                config_name=config.name,
                trial=trial_idx,
                status=RunStatus.QUEUED,
                passed=None,
                git_sha=self._git_sha,
            )
            self._store.create_run(queued_run)
            future = self._executor.submit(
                self._execute_single,
                task,
                task_dir,
                config,
                trial_idx,
                run_id,
            )
            with self._lock:
                self._futures[run_id] = future
            run_ids.append(run_id)

        return run_ids

    def wait(self, run_ids: Sequence[str] | None = None) -> list[Run]:
        """Wait for the specified (or all submitted) runs to finish and return stored Runs."""
        with self._lock:
            target_ids = list(run_ids) if run_ids is not None else list(self._futures.keys())
            futures = [self._futures[rid] for rid in target_ids if rid in self._futures]

        for fut in futures:
            fut.result()

        results: list[Run] = []
        for rid in target_ids:
            saved = self._store.get_run(rid)
            if saved is not None:
                results.append(saved)
        return results

    def shutdown(self, *, wait: bool = True) -> None:
        """Shut down the worker thread pool."""
        self._executor.shutdown(wait=wait)

    def _execute_single(
        self,
        task: TaskSpec,
        task_dir: Path,
        config: AgentConfig,
        trial: int,
        run_id: str,
    ) -> RunOutcome | None:
        recorder = EventRecorder(
            self._store,
            extra_secrets=_extract_host_secrets(self._settings),
            enable_otel=bool(self._settings.otel_exporter_endpoint),
        )
        try:
            llm = self._llm_factory(config, self._settings)
            runner = AgentRunner(
                docker_runtime=self._settings.docker_runtime,
                sandbox_factory=self._sandbox_factory,
                on_run_start=recorder.on_run_start,
                on_event=recorder,
                on_run_finish=recorder.on_run_finish,
                grader=self._grader,
            )
            return runner.run(
                task,
                config,
                llm,
                task_dir=task_dir,
                trial=trial,
                run_id=run_id,
                git_sha=self._git_sha,
            )
        except Exception as exc:
            now = datetime.now(UTC)
            failed = Run(
                id=run_id,
                task_id=task.id,
                config_name=config.name,
                trial=trial,
                status=RunStatus.INFRA_ERROR,
                passed=None,
                started_at=now,
                ended_at=now,
                git_sha=self._git_sha,
            )
            self._store.save_run(failed)
            existing_events = self._store.get_events(run_id)
            recorder.record(
                Event(
                    run_id=run_id,
                    seq=len(existing_events),
                    type=EventType.RUN_FINISHED,
                    timestamp=now,
                    payload={"status": RunStatus.INFRA_ERROR.value},
                    error=f"Worker error: {exc}",
                )
            )
            return None
