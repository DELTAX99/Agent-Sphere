"""Typer command-line interface for running, inspecting, tracing, and comparing evaluations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from agentsphere.agent import GraderCallback, SandboxFactory
from agentsphere.api.worker import (
    LLMFactory,
    RunPool,
    resolve_config_path,
    resolve_task_dir,
)
from agentsphere.config import Settings, get_settings
from agentsphere.eval import format_pass_rate, render_comparison_markdown, summarize_runs
from agentsphere.models import AgentConfig
from agentsphere.sandbox import cleanup_orphans
from agentsphere.store import ResultsStore

app = typer.Typer(
    name="agentsphere",
    help="AgentSphere: sandboxed evaluation platform for LLM agents.",
    no_args_is_help=True,
)


def _load_settings(db: str | None) -> Settings:
    settings = get_settings()
    if db is not None:
        settings = settings.model_copy(update={"database_url": db})
    return settings


def _make_pool(
    *,
    store: ResultsStore,
    settings: Settings,
    concurrency: int | None = None,
    llm_factory: LLMFactory | None = None,
    sandbox_factory: SandboxFactory | None = None,
    grader: GraderCallback | None = None,
) -> RunPool:
    return RunPool(
        store=store,
        settings=settings,
        concurrency=concurrency,
        llm_factory=llm_factory,
        sandbox_factory=sandbox_factory,
        grader=grader,
    )


def _resolve_config_name(ref: str, settings: Settings) -> tuple[str, AgentConfig | None]:
    try:
        path = resolve_config_path(ref, settings.configs_dir)
    except FileNotFoundError:
        return ref, None
    cfg = AgentConfig.from_yaml(path)
    return cfg.name, cfg


@app.command("run")
def run_cmd(
    task: Annotated[str, typer.Argument(help="Task ID under tasks/ or path to task folder.")],
    config: Annotated[str, typer.Option("--config", "-c", help="Agent config name or YAML path.")],
    trials: Annotated[int, typer.Option("--trials", "-n", min=1, help="Number of trials.")] = 1,
    concurrency: Annotated[
        int | None,
        typer.Option("--concurrency", min=1, help="Worker pool concurrency (default from config)."),
    ] = None,
    db: Annotated[
        str | None, typer.Option("--db", help="Override SQLAlchemy database URL.")
    ] = None,
) -> None:
    """Run an agent configuration on a task for N trials inside isolated sandboxes."""
    settings = _load_settings(db)
    try:
        task_dir = resolve_task_dir(task, settings.tasks_dir)
        config_path = resolve_config_path(config, settings.configs_dir)
        agent_cfg = AgentConfig.from_yaml(config_path)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    store = ResultsStore(settings.database_url)
    pool = _make_pool(store=store, settings=settings, concurrency=concurrency)
    try:
        run_ids = pool.submit_trials(task_dir=task_dir, config=agent_cfg, trials=trials)
        typer.echo(
            f"Queued {len(run_ids)} trial(s) for task '{task_dir.name}' "
            f"with config '{agent_cfg.name}' (concurrency={pool.concurrency})..."
        )
        completed = pool.wait(run_ids)
        for item in completed:
            dur = (
                f"{(item.ended_at - item.started_at).total_seconds():.2f}s"
                if item.started_at and item.ended_at
                else "n/a"
            )
            typer.echo(
                f"  {item.id}  status={item.status.value}  passed={item.passed}  "
                f"steps={item.steps}  tokens={item.input_tokens}+{item.output_tokens}  "
                f"cost=${item.cost_usd:.6f}  duration={dur}"
            )
        summary = summarize_runs(completed)
        typer.echo(
            f"Summary: {format_pass_rate(summary)}  total_cost=${summary.total_cost_usd:.6f}"
        )
    finally:
        pool.shutdown(wait=True)
        store.close()


@app.command("show")
def show_cmd(
    run_id: Annotated[str, typer.Argument(help="Run ID to inspect.")],
    db: Annotated[
        str | None, typer.Option("--db", help="Override SQLAlchemy database URL.")
    ] = None,
) -> None:
    """Show run status, scores, token usage, cost, and check results."""
    settings = _load_settings(db)
    store = ResultsStore(settings.database_url)
    try:
        run = store.get_run(run_id)
        if run is None:
            typer.echo(f"Error: Run {run_id!r} not found.", err=True)
            raise typer.Exit(code=1)

        checks = store.get_check_results(run_id)
        dur = (
            f"{(run.ended_at - run.started_at).total_seconds():.2f}s"
            if run.started_at and run.ended_at
            else "n/a"
        )
        typer.echo(f"Run:          {run.id}")
        typer.echo(f"Task:         {run.task_id}")
        typer.echo(f"Config:       {run.config_name} (trial {run.trial})")
        typer.echo(f"Status:       {run.status.value}")
        typer.echo(f"Passed:       {run.passed}")
        typer.echo(f"Duration:     {dur}")
        typer.echo(f"Steps:        {run.steps}")
        typer.echo(f"Tokens:       {run.input_tokens} in / {run.output_tokens} out")
        typer.echo(f"Cost (USD):   ${run.cost_usd:.6f}")
        if run.git_sha:
            typer.echo(f"Git SHA:      {run.git_sha}")
        if run.image_digest:
            typer.echo(f"Image digest: {run.image_digest}")

        if checks:
            typer.echo("Checks:")
            for chk in checks:
                mark = "PASS" if chk.passed else "FAIL"
                typer.echo(f"  [{chk.check_index}] {mark} (exit={chk.exit_code}) {chk.output}")
    finally:
        store.close()


@app.command("trace")
def trace_cmd(
    run_id: Annotated[str, typer.Argument(help="Run ID whose telemetry trace to print.")],
    db: Annotated[
        str | None, typer.Option("--db", help="Override SQLAlchemy database URL.")
    ] = None,
) -> None:
    """Print the full ordered telemetry event trace for a run."""
    settings = _load_settings(db)
    store = ResultsStore(settings.database_url)
    try:
        run = store.get_run(run_id)
        if run is None:
            typer.echo(f"Error: Run {run_id!r} not found.", err=True)
            raise typer.Exit(code=1)

        events = store.get_events(run_id)
        for ev in events:
            dur = f" ({ev.duration_ms:.1f}ms)" if ev.duration_ms is not None else ""
            payload_str = json.dumps(ev.payload, sort_keys=True)
            err_str = f" ERROR={ev.error}" if ev.error else ""
            typer.echo(
                f"[{ev.seq:03d}] {ev.timestamp.isoformat()} {ev.type.value}{dur} "
                f"{payload_str}{err_str}"
            )
    finally:
        store.close()


@app.command("compare")
def compare_cmd(
    config_a: Annotated[str, typer.Argument(help="First config name or YAML path.")],
    config_b: Annotated[str, typer.Argument(help="Second config name or YAML path.")],
    task: Annotated[
        list[str] | None,
        typer.Option(
            "--task",
            "-t",
            help="Task ID/path to execute before comparing (repeat for multiple tasks).",
        ),
    ] = None,
    all_tasks: Annotated[
        bool,
        typer.Option("--all-tasks", help="Run all tasks under tasks/ before comparing."),
    ] = False,
    trials: Annotated[
        int,
        typer.Option("--trials", "-n", min=1, help="Trials per task/config when executing."),
    ] = 5,
    concurrency: Annotated[
        int | None,
        typer.Option("--concurrency", min=1, help="Worker pool concurrency when running trials."),
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option("--out", "-o", help="Optional file path to write the Markdown report."),
    ] = None,
    db: Annotated[
        str | None, typer.Option("--db", help="Override SQLAlchemy database URL.")
    ] = None,
) -> None:
    """Compare two agent configurations side by side in Markdown (optionally running trials)."""
    settings = _load_settings(db)
    name_a, cfg_a = _resolve_config_name(config_a, settings)
    name_b, cfg_b = _resolve_config_name(config_b, settings)

    task_dirs: list[Path] = []
    if all_tasks:
        task_dirs = sorted(p.parent for p in settings.tasks_dir.glob("*/task.yaml") if p.is_file())
        if not task_dirs:
            typer.echo(f"Error: No tasks found under {settings.tasks_dir}.", err=True)
            raise typer.Exit(code=1)
    elif task:
        for ref in task:
            try:
                task_dirs.append(resolve_task_dir(ref, settings.tasks_dir))
            except FileNotFoundError as exc:
                typer.echo(f"Error: {exc}", err=True)
                raise typer.Exit(code=1) from exc

    store = ResultsStore(settings.database_url)
    try:
        selected_task_ids: set[str] | None = None
        if task_dirs:
            if cfg_a is None or cfg_b is None:
                missing = config_a if cfg_a is None else config_b
                typer.echo(f"Error: Config file {missing!r} not found for execution.", err=True)
                raise typer.Exit(code=1)

            selected_task_ids = {d.name for d in task_dirs}
            pool = _make_pool(store=store, settings=settings, concurrency=concurrency)
            try:
                submitted: list[str] = []
                for tdir in task_dirs:
                    submitted.extend(pool.submit_trials(task_dir=tdir, config=cfg_a, trials=trials))
                    submitted.extend(pool.submit_trials(task_dir=tdir, config=cfg_b, trials=trials))
                pool.wait(submitted)
            finally:
                pool.shutdown(wait=True)

        runs_a = store.list_runs(config_name=name_a)
        runs_b = store.list_runs(config_name=name_b)
        if selected_task_ids is not None:
            runs_a = [r for r in runs_a if r.task_id in selected_task_ids]
            runs_b = [r for r in runs_b if r.task_id in selected_task_ids]

        report = render_comparison_markdown(name_a, runs_a, name_b, runs_b)
        if out is not None:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(report, encoding="utf-8")
        typer.echo(report, nl=False)
    finally:
        store.close()


@app.command("cleanup")
def cleanup_cmd(
    run_id: Annotated[
        str | None,
        typer.Option("--run-id", help="Optional specific agentsphere.run_id label to remove."),
    ] = None,
) -> None:
    """Remove orphaned Docker containers labeled with agentsphere.run_id."""
    removed = cleanup_orphans(run_id=run_id)
    if not removed:
        typer.echo("No orphan containers found.")
        return
    typer.echo(f"Removed {len(removed)} orphan container(s):")
    for cid in removed:
        typer.echo(f"  {cid[:12]}")
