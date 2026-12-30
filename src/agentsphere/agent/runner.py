"""Agent execution loop enforcing step, token, and wall-clock budgets."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from docker.errors import DockerException
from fastmcp import Client
from pydantic import BaseModel, ConfigDict, Field

from agentsphere.agent.llm import (
    LLMClient,
    LLMError,
    Message,
    ToolCall,
    ToolDefinition,
)
from agentsphere.models import (
    AgentConfig,
    CheckResult,
    Event,
    EventType,
    ExecResult,
    Run,
    RunStatus,
    TaskSpec,
)
from agentsphere.sandbox import (
    WORKSPACE_ROOT,
    Sandbox,
    SandboxError,
    pack_directory_to_tar,
)
from agentsphere.tools import create_tool_server

_EVENT_PREVIEW_CHARS = 1000


class RunnerSandbox(Protocol):
    """Minimal Sandbox protocol required by AgentRunner."""

    @property
    def image_digest(self) -> str | None: ...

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

    def export_workspace(self, *, timeout_s: int = 30) -> bytes: ...

    def destroy(self) -> None: ...


EventCallback = Callable[[Event], None]
RunStartCallback = Callable[[Run], None]
RunFinishCallback = Callable[[Run, list[CheckResult]], None]
GraderCallback = Callable[[TaskSpec, bytes, Path | None, str], tuple[bool, list[CheckResult]]]
SandboxFactory = Callable[[TaskSpec, str], RunnerSandbox]


class RunOutcome(BaseModel):
    """Complete result returned by AgentRunner.run / arun."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    run: Run
    final_answer: str = ""
    messages: list[Message] = Field(default_factory=list)
    events: list[Event] = Field(default_factory=list)
    check_results: list[CheckResult] = Field(default_factory=list)
    workspace_tar: bytes | None = Field(default=None, repr=False)


def _truncate_text(text: str, limit: int = _EVENT_PREVIEW_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "...[truncated]"


def _format_tool_result(call_res: Any) -> tuple[str, bool]:
    is_error = bool(getattr(call_res, "is_error", False))
    structured = getattr(call_res, "structured_content", None)
    if not is_error and structured is not None:
        return json.dumps(structured, sort_keys=True), False

    blocks = getattr(call_res, "content", None) or []
    parts = [str(getattr(block, "text", block)) for block in blocks]
    text = "\n".join(parts).strip()
    if not text and structured is not None:
        text = json.dumps(structured, sort_keys=True)
    return text, is_error


class AgentRunner:
    """Runs an LLM agent against a task inside an isolated sandbox with strict budgets."""

    def __init__(
        self,
        *,
        docker_runtime: str | None = None,
        sandbox_factory: SandboxFactory | None = None,
        on_run_start: RunStartCallback | None = None,
        on_event: EventCallback | None = None,
        on_run_finish: RunFinishCallback | None = None,
        grader: GraderCallback | None = None,
    ) -> None:
        self._docker_runtime = docker_runtime
        self._sandbox_factory = sandbox_factory or self._default_sandbox_factory
        self._on_run_start = on_run_start
        self._on_event = on_event
        self._on_run_finish = on_run_finish
        self._grader = grader

    def _default_sandbox_factory(self, task: TaskSpec, run_id: str) -> Sandbox:
        return Sandbox(
            image=task.image,
            run_id=run_id,
            runtime=self._docker_runtime,
        )

    def run(
        self,
        task: TaskSpec,
        config: AgentConfig,
        llm: LLMClient,
        *,
        task_dir: Path | None = None,
        trial: int = 1,
        run_id: str | None = None,
        git_sha: str | None = None,
    ) -> RunOutcome:
        """Execute a single trial synchronously."""
        return asyncio.run(
            self.arun(
                task,
                config,
                llm,
                task_dir=task_dir,
                trial=trial,
                run_id=run_id,
                git_sha=git_sha,
            )
        )

    async def arun(
        self,
        task: TaskSpec,
        config: AgentConfig,
        llm: LLMClient,
        *,
        task_dir: Path | None = None,
        trial: int = 1,
        run_id: str | None = None,
        git_sha: str | None = None,
    ) -> RunOutcome:
        """Execute a single trial asynchronously with live event hooks and guaranteed teardown."""
        effective_run_id = run_id or uuid.uuid4().hex
        started_at = datetime.now(UTC)
        run_record = Run(
            id=effective_run_id,
            task_id=task.id,
            config_name=config.name,
            trial=trial,
            status=RunStatus.RUNNING,
            passed=None,
            started_at=started_at,
            git_sha=git_sha,
        )
        events: list[Event] = []
        messages: list[Message] = []
        check_results: list[CheckResult] = []
        final_answer = ""
        workspace_tar: bytes | None = None

        def _emit(
            event_type: EventType,
            *,
            payload: dict[str, Any] | None = None,
            duration_ms: float | None = None,
            error: str | None = None,
        ) -> None:
            event = Event(
                run_id=effective_run_id,
                seq=len(events),
                type=event_type,
                timestamp=datetime.now(UTC),
                duration_ms=duration_ms,
                payload=payload or {},
                error=error,
            )
            events.append(event)
            if self._on_event is not None:
                self._on_event(event)

        if self._on_run_start is not None:
            self._on_run_start(run_record)

        _emit(
            EventType.RUN_STARTED,
            payload={
                "task_id": task.id,
                "config_name": config.name,
                "trial": trial,
                "image": task.image,
                "limits": task.limits.model_dump(),
            },
        )

        sandbox = self._sandbox_factory(task, effective_run_id)
        try:
            try:
                await asyncio.to_thread(sandbox.start)
                run_record.image_digest = sandbox.image_digest
                if task_dir is not None:
                    files_dir = task_dir / task.files
                    if files_dir.is_dir():
                        initial_tar = await asyncio.to_thread(pack_directory_to_tar, files_dir)
                        await asyncio.to_thread(
                            sandbox.load_tar,
                            initial_tar,
                            dest=WORKSPACE_ROOT,
                            timeout_s=30,
                        )
            except (SandboxError, DockerException, OSError) as exc:
                run_record.status = RunStatus.INFRA_ERROR
                run_record.passed = None
                run_record.ended_at = datetime.now(UTC)
                _emit(
                    EventType.RUN_FINISHED,
                    payload={"status": run_record.status.value},
                    error=f"Sandbox setup failed: {exc}",
                )
                if self._on_run_finish is not None:
                    self._on_run_finish(run_record, check_results)
                return RunOutcome(run=run_record, events=events)

            mcp = create_tool_server(
                sandbox,
                max_command_timeout_s=task.limits.command_seconds,
                allowed_tools=config.tools,
            )

            if config.system_prompt:
                messages.append(Message(role="system", content=config.system_prompt))
            messages.append(Message(role="user", content=task.prompt))

            deadline = time.monotonic() + task.limits.wall_seconds

            async with Client(mcp) as mcp_client:
                mcp_tools = await mcp_client.list_tools()
                tool_defs = [
                    ToolDefinition(
                        name=t.name,
                        description=t.description or "",
                        input_schema=dict(t.input_schema or {}),
                    )
                    for t in mcp_tools
                ]

                final_answer = await self._run_loop(
                    task=task,
                    llm=llm,
                    mcp_client=mcp_client,
                    tool_defs=tool_defs,
                    messages=messages,
                    run_record=run_record,
                    deadline=deadline,
                    emit=_emit,
                )

            if run_record.status != RunStatus.INFRA_ERROR:
                try:
                    workspace_tar = await asyncio.to_thread(sandbox.export_workspace)
                except (SandboxError, DockerException, OSError) as exc:
                    run_record.status = RunStatus.INFRA_ERROR
                    run_record.passed = None
                    run_record.ended_at = datetime.now(UTC)
                    _emit(
                        EventType.RUN_FINISHED,
                        payload={"status": run_record.status.value},
                        error=f"Workspace export failed: {exc}",
                    )
                    if self._on_run_finish is not None:
                        self._on_run_finish(run_record, check_results)
                    return RunOutcome(
                        run=run_record,
                        final_answer=final_answer,
                        messages=messages,
                        events=events,
                    )

            if (
                self._grader is not None
                and workspace_tar is not None
                and run_record.status != RunStatus.INFRA_ERROR
            ):
                try:
                    passed, check_results = await asyncio.to_thread(
                        self._grader,
                        task,
                        workspace_tar,
                        task_dir,
                        effective_run_id,
                    )
                    run_record.passed = passed
                    for check_res in check_results:
                        _emit(
                            EventType.CHECK_RESULT,
                            payload={
                                "check_index": check_res.check_index,
                                "passed": check_res.passed,
                                "exit_code": check_res.exit_code,
                                "output": _truncate_text(check_res.output),
                            },
                        )
                except (SandboxError, DockerException, OSError) as exc:
                    run_record.status = RunStatus.INFRA_ERROR
                    run_record.passed = None
                    run_record.ended_at = datetime.now(UTC)
                    _emit(
                        EventType.RUN_FINISHED,
                        payload={"status": run_record.status.value},
                        error=f"Grader failed: {exc}",
                    )
                    if self._on_run_finish is not None:
                        self._on_run_finish(run_record, check_results)
                    return RunOutcome(
                        run=run_record,
                        final_answer=final_answer,
                        messages=messages,
                        events=events,
                        workspace_tar=workspace_tar,
                    )
        finally:
            await asyncio.to_thread(sandbox.destroy)

        run_record.ended_at = datetime.now(UTC)
        total_ms = round((run_record.ended_at - started_at).total_seconds() * 1000.0, 2)
        _emit(
            EventType.RUN_FINISHED,
            duration_ms=total_ms,
            payload={
                "status": run_record.status.value,
                "passed": run_record.passed,
                "steps": run_record.steps,
                "input_tokens": run_record.input_tokens,
                "output_tokens": run_record.output_tokens,
                "cost_usd": run_record.cost_usd,
            },
        )
        if self._on_run_finish is not None:
            self._on_run_finish(run_record, check_results)
        return RunOutcome(
            run=run_record,
            final_answer=final_answer,
            messages=messages,
            events=events,
            check_results=check_results,
            workspace_tar=workspace_tar,
        )

    async def _run_loop(
        self,
        *,
        task: TaskSpec,
        llm: LLMClient,
        mcp_client: Client[Any],
        tool_defs: list[ToolDefinition],
        messages: list[Message],
        run_record: Run,
        deadline: float,
        emit: Callable[..., None],
    ) -> str:
        final_answer = ""

        while True:
            remaining_s = deadline - time.monotonic()
            if remaining_s <= 0:
                run_record.status = RunStatus.TIMEOUT
                emit(
                    EventType.LIMIT_HIT,
                    payload={"limit": "wall_seconds", "max": task.limits.wall_seconds},
                )
                return final_answer

            if run_record.steps >= task.limits.max_steps:
                run_record.status = RunStatus.STEP_LIMIT
                emit(
                    EventType.LIMIT_HIT,
                    payload={"limit": "max_steps", "max": task.limits.max_steps},
                )
                return final_answer

            llm_started = time.perf_counter()
            try:
                response = await asyncio.wait_for(
                    asyncio.to_thread(llm.complete, list(messages), list(tool_defs)),
                    timeout=remaining_s,
                )
            except TimeoutError:
                run_record.status = RunStatus.TIMEOUT
                emit(
                    EventType.LIMIT_HIT,
                    duration_ms=round((time.perf_counter() - llm_started) * 1000.0, 2),
                    payload={"limit": "wall_seconds", "max": task.limits.wall_seconds},
                )
                return final_answer
            except (LLMError, Exception) as exc:
                run_record.status = RunStatus.AGENT_ERROR
                emit(
                    EventType.LLM_CALL,
                    duration_ms=round((time.perf_counter() - llm_started) * 1000.0, 2),
                    error=str(exc),
                )
                return final_answer

            llm_ms = round((time.perf_counter() - llm_started) * 1000.0, 2)
            run_record.steps += 1
            run_record.input_tokens += response.usage.input_tokens
            run_record.output_tokens += response.usage.output_tokens
            run_record.cost_usd = round(run_record.cost_usd + response.cost_usd, 8)

            emit(
                EventType.LLM_CALL,
                duration_ms=llm_ms,
                payload={
                    "step": run_record.steps,
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens,
                    "tool_calls": [tc.name for tc in response.tool_calls],
                    "text": _truncate_text(response.text),
                },
            )

            messages.append(
                Message(
                    role="assistant",
                    content=response.text,
                    tool_calls=response.tool_calls,
                )
            )

            total_tokens = run_record.input_tokens + run_record.output_tokens
            if total_tokens > task.limits.max_tokens:
                run_record.status = RunStatus.TOKEN_LIMIT
                emit(
                    EventType.LIMIT_HIT,
                    payload={
                        "limit": "max_tokens",
                        "max": task.limits.max_tokens,
                        "used": total_tokens,
                    },
                )
                return final_answer

            if not response.tool_calls:
                final_answer = response.text
                run_record.status = RunStatus.COMPLETED
                return final_answer

            if total_tokens >= task.limits.max_tokens:
                run_record.status = RunStatus.TOKEN_LIMIT
                emit(
                    EventType.LIMIT_HIT,
                    payload={
                        "limit": "max_tokens",
                        "max": task.limits.max_tokens,
                        "used": total_tokens,
                    },
                )
                return final_answer

            timed_out = await self._execute_tool_calls(
                tool_calls=response.tool_calls,
                mcp_client=mcp_client,
                messages=messages,
                task=task,
                deadline=deadline,
                emit=emit,
            )
            if timed_out:
                run_record.status = RunStatus.TIMEOUT
                return final_answer

    async def _execute_tool_calls(
        self,
        *,
        tool_calls: list[ToolCall],
        mcp_client: Client[Any],
        messages: list[Message],
        task: TaskSpec,
        deadline: float,
        emit: Callable[..., None],
    ) -> bool:
        for tc in tool_calls:
            remaining_s = deadline - time.monotonic()
            if remaining_s <= 0:
                emit(
                    EventType.LIMIT_HIT,
                    payload={"limit": "wall_seconds", "max": task.limits.wall_seconds},
                )
                return True

            tool_started = time.perf_counter()
            try:
                call_res = await asyncio.wait_for(
                    mcp_client.call_tool(tc.name, tc.arguments, raise_on_error=False),
                    timeout=remaining_s,
                )
                output_text, is_error = _format_tool_result(call_res)
            except TimeoutError:
                emit(
                    EventType.LIMIT_HIT,
                    duration_ms=round((time.perf_counter() - tool_started) * 1000.0, 2),
                    payload={
                        "limit": "wall_seconds",
                        "max": task.limits.wall_seconds,
                        "tool": tc.name,
                    },
                )
                return True
            except Exception as exc:
                output_text = f"Tool error ({tc.name}): {exc}"
                is_error = True

            tool_ms = round((time.perf_counter() - tool_started) * 1000.0, 2)
            emit(
                EventType.TOOL_CALL,
                duration_ms=tool_ms,
                payload={
                    "tool": tc.name,
                    "arguments": tc.arguments,
                    "is_error": is_error,
                    "output": _truncate_text(output_text),
                },
                error=output_text if is_error else None,
            )
            messages.append(
                Message(
                    role="tool",
                    content=output_text,
                    tool_call_id=tc.id,
                    tool_name=tc.name,
                    is_error=is_error,
                )
            )
        return False
