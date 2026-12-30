"""Token-authenticated FastAPI REST API for queuing and inspecting AgentSphere runs."""

from __future__ import annotations

import hmac
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Response, status
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from agentsphere.agent import GraderCallback, SandboxFactory
from agentsphere.api.worker import (
    LLMFactory,
    RunPool,
    resolve_config_path,
    resolve_task_dir,
)
from agentsphere.config import Settings, get_settings
from agentsphere.eval import MetricsSummary, render_comparison_markdown, summarize_runs
from agentsphere.models import AgentConfig, CheckResult, Event, Run
from agentsphere.store import ResultsStore


class CreateRunsRequest(BaseModel):
    """Payload accepted by POST /runs."""

    task: str = Field(min_length=1)
    config: str = Field(min_length=1)
    trials: int = Field(default=1, ge=1, le=100)


class CreateRunsResponse(BaseModel):
    """Response returned by POST /runs after queueing trials."""

    run_ids: list[str]
    task_id: str
    config_name: str
    trials: int
    status: str = "queued"


class RunDetailResponse(BaseModel):
    """Response returned by GET /runs/{id}."""

    run: Run
    check_results: list[CheckResult]


class RunEventsResponse(BaseModel):
    """Response returned by GET /runs/{id}/events."""

    run_id: str
    events: list[Event]


class CompareResponse(BaseModel):
    """JSON response returned by GET /compare."""

    config_a: str
    config_b: str
    task_id: str | None = None
    summary_a: MetricsSummary
    summary_b: MetricsSummary
    markdown: str


def create_app(
    *,
    settings: Settings | None = None,
    store: ResultsStore | None = None,
    pool: RunPool | None = None,
    llm_factory: LLMFactory | None = None,
    sandbox_factory: SandboxFactory | None = None,
    grader: GraderCallback | None = None,
) -> FastAPI:
    """Create a FastAPI application bound to a ResultsStore and bounded RunPool."""
    cfg = settings or get_settings()
    owns_store = store is None
    active_store = store or ResultsStore(cfg.database_url)
    owns_pool = pool is None
    active_pool = pool or RunPool(
        store=active_store,
        settings=cfg,
        llm_factory=llm_factory,
        sandbox_factory=sandbox_factory,
        grader=grader,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            if owns_pool:
                active_pool.shutdown(wait=True)
            if owns_store:
                active_store.close()

    api = FastAPI(
        title="AgentSphere API",
        version="0.1.0",
        lifespan=lifespan,
    )
    api.state.store = active_store
    api.state.pool = active_pool
    api.state.settings = cfg

    def require_token(authorization: str | None = Header(default=None)) -> None:
        if cfg.api_token is None or not cfg.api_token.get_secret_value().strip():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="AGENTSPHERE_API_TOKEN is not configured; refusing unauthenticated access.",
            )
        expected = cfg.api_token.get_secret_value()
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing Bearer authorization token.",
            )
        provided = authorization.removeprefix("Bearer ").strip()
        if not hmac.compare_digest(provided, expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid authorization token.",
            )

    @api.post(
        "/runs",
        response_model=CreateRunsResponse,
        status_code=status.HTTP_202_ACCEPTED,
        dependencies=[Depends(require_token)],
    )
    def post_runs(req: CreateRunsRequest) -> CreateRunsResponse:
        try:
            task_dir = resolve_task_dir(req.task, cfg.tasks_dir)
            config_path = resolve_config_path(req.config, cfg.configs_dir)
            agent_cfg = AgentConfig.from_yaml(config_path)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        run_ids = active_pool.submit_trials(
            task_dir=task_dir,
            config=agent_cfg,
            trials=req.trials,
        )
        return CreateRunsResponse(
            run_ids=run_ids,
            task_id=task_dir.name,
            config_name=agent_cfg.name,
            trials=req.trials,
            status="queued",
        )

    @api.get(
        "/runs/{run_id}",
        response_model=RunDetailResponse,
        dependencies=[Depends(require_token)],
    )
    def get_run(run_id: str) -> RunDetailResponse:
        run = active_store.get_run(run_id)
        if run is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Run {run_id!r} not found.",
            )
        checks = active_store.get_check_results(run_id)
        return RunDetailResponse(run=run, check_results=checks)

    @api.get(
        "/runs/{run_id}/events",
        response_model=RunEventsResponse,
        dependencies=[Depends(require_token)],
    )
    def get_run_events(run_id: str) -> RunEventsResponse:
        run = active_store.get_run(run_id)
        if run is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Run {run_id!r} not found.",
            )
        events = active_store.get_events(run_id)
        return RunEventsResponse(run_id=run_id, events=events)

    @api.get(
        "/compare",
        response_model=CompareResponse,
        dependencies=[Depends(require_token)],
    )
    def get_compare(
        config_a: str = Query(..., min_length=1),
        config_b: str = Query(..., min_length=1),
        task_id: str | None = Query(default=None),
        output_format: Literal["json", "markdown"] = Query(default="json", alias="format"),
    ) -> CompareResponse | Response:
        runs_a = active_store.list_runs(config_name=config_a, task_id=task_id)
        runs_b = active_store.list_runs(config_name=config_b, task_id=task_id)
        markdown = render_comparison_markdown(config_a, runs_a, config_b, runs_b)
        if output_format == "markdown":
            return PlainTextResponse(content=markdown, media_type="text/markdown")
        return CompareResponse(
            config_a=config_a,
            config_b=config_b,
            task_id=task_id,
            summary_a=summarize_runs(runs_a),
            summary_b=summarize_runs(runs_b),
            markdown=markdown,
        )

    return api


app = create_app()
