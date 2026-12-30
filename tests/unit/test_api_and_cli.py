"""Unit tests for FastAPI REST endpoints, auth, worker pool, Typer CLI, and Markdown reports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from typer.testing import CliRunner

import agentsphere.cli as cli_module
from agentsphere.agent import LLMClient, LLMResponse, ScriptedLLM, TokenUsage, ToolCall
from agentsphere.api import RunPool, create_app
from agentsphere.config import Settings
from agentsphere.models import AgentConfig, CheckResult, ExecResult, TaskSpec
from agentsphere.store import ResultsStore


class _StubSandbox:
    image_digest = "sha256:unit-test"

    def start(self) -> None:
        pass

    def resolve_workspace_path(self, path: str, *, timeout_s: int = 5) -> str:
        _ = timeout_s
        return path if path.startswith("/workspace") else f"/workspace/{path}"

    def exec(
        self,
        argv: list[str],
        timeout_s: int,
        stdin: bytes | None = None,
    ) -> ExecResult:
        _ = (argv, timeout_s, stdin)
        return ExecResult(exit_code=0, stdout="ok\n", stderr="")

    def load_tar(
        self,
        tar_bytes: bytes,
        *,
        dest: str = "/workspace",
        timeout_s: int = 30,
    ) -> None:
        _ = (tar_bytes, dest, timeout_s)

    def export_workspace(self, *, timeout_s: int = 30) -> bytes:
        _ = timeout_s
        return b"tar"

    def destroy(self) -> None:
        pass


def _make_task_and_configs(tmp_path: Path) -> tuple[Path, Path]:
    tasks_dir = tmp_path / "tasks"
    task_dir = tasks_dir / "toy-task"
    (task_dir / "files").mkdir(parents=True)
    (task_dir / "task.yaml").write_text(
        """\
id: toy-task
prompt: "Solve toy task."
checks:
  - type: command
    run: "true"
""",
        encoding="utf-8",
    )

    configs_dir = tmp_path / "configs"
    configs_dir.mkdir(parents=True)
    (configs_dir / "cfg-a.yaml").write_text(
        """\
name: cfg-a
provider: scripted
model: scripted-a
""",
        encoding="utf-8",
    )
    (configs_dir / "cfg-b.yaml").write_text(
        """\
name: cfg-b
provider: scripted
model: scripted-b
""",
        encoding="utf-8",
    )
    return tasks_dir, configs_dir


def _scripted_llm_factory(config: AgentConfig, _settings: Settings) -> LLMClient:
    if config.name == "cfg-a":
        return ScriptedLLM(
            [
                LLMResponse(
                    tool_calls=[
                        ToolCall(id="1", name="run_command", arguments={"command": "echo a"})
                    ],
                    usage=TokenUsage(input_tokens=100, output_tokens=20),
                    cost_usd=0.001,
                ),
                LLMResponse(
                    text="Solved cleanly.",
                    usage=TokenUsage(input_tokens=120, output_tokens=15),
                    cost_usd=0.001,
                ),
            ]
        )
    return ScriptedLLM(
        [
            LLMResponse(
                text="Claimed done without tools.",
                usage=TokenUsage(input_tokens=80, output_tokens=10),
                cost_usd=0.0005,
            )
        ]
    )


def _deterministic_grader(
    _task: TaskSpec,
    _tar: bytes,
    _task_dir: Path | None,
    run_id: str,
) -> tuple[bool, list[CheckResult]]:
    passed = "-cfg-a-" in run_id
    return passed, [
        CheckResult(
            run_id=run_id,
            check_index=0,
            passed=passed,
            exit_code=0 if passed else 1,
            output="ok" if passed else "failed check",
        )
    ]


def test_api_fail_closed_auth_and_end_to_end_endpoints(tmp_path: Path) -> None:
    tasks_dir, configs_dir = _make_task_and_configs(tmp_path)
    db_url = f"sqlite:///{(tmp_path / 'api.db').as_posix()}"

    # 1. Fail closed (503) when api_token is not configured.
    no_token_settings = Settings(
        _env_file=None,
        database_url=db_url,
        api_token=None,
        tasks_dir=tasks_dir,
        configs_dir=configs_dir,
    )
    unauth_app = create_app(
        settings=no_token_settings,
        llm_factory=_scripted_llm_factory,
        sandbox_factory=lambda _t, _rid: _StubSandbox(),
        grader=_deterministic_grader,
    )
    with TestClient(unauth_app) as client:
        resp = client.get("/compare", params={"config_a": "cfg-a", "config_b": "cfg-b"})
        assert resp.status_code == 503

    # 2. Enforce Bearer token and exercise POST /runs, GET /runs/{id}, /events, /compare.
    settings = Settings(
        _env_file=None,
        database_url=db_url,
        api_token=SecretStr("top-secret-local-token"),
        worker_concurrency=2,
        tasks_dir=tasks_dir,
        configs_dir=configs_dir,
    )
    api = create_app(
        settings=settings,
        llm_factory=_scripted_llm_factory,
        sandbox_factory=lambda _t, _rid: _StubSandbox(),
        grader=_deterministic_grader,
    )
    auth_headers = {"Authorization": "Bearer top-secret-local-token"}

    with TestClient(api) as client:
        assert client.get("/runs/nonexistent").status_code == 401
        assert (
            client.get(
                "/runs/nonexistent",
                headers={"Authorization": "Bearer wrong-token"},
            ).status_code
            == 401
        )
        assert client.get("/runs/nonexistent", headers=auth_headers).status_code == 404

        post_a = client.post(
            "/runs",
            headers=auth_headers,
            json={"task": "toy-task", "config": "cfg-a", "trials": 2},
        )
        assert post_a.status_code == 202
        ids_a = post_a.json()["run_ids"]
        assert len(ids_a) == 2

        post_b = client.post(
            "/runs",
            headers=auth_headers,
            json={"task": "toy-task", "config": "cfg-b", "trials": 2},
        )
        assert post_b.status_code == 202
        ids_b = post_b.json()["run_ids"]

        # Wait for background worker pool to complete all queued jobs.
        api.state.pool.wait(ids_a + ids_b)

        detail = client.get(f"/runs/{ids_a[0]}", headers=auth_headers)
        assert detail.status_code == 200
        body = detail.json()
        assert body["run"]["status"] == "completed"
        assert body["run"]["passed"] is True
        assert len(body["check_results"]) == 1

        events_resp = client.get(f"/runs/{ids_a[0]}/events", headers=auth_headers)
        assert events_resp.status_code == 200
        event_types = [e["type"] for e in events_resp.json()["events"]]
        assert event_types[0] == "run_started"
        assert event_types[-1] == "run_finished"

        cmp_json = client.get(
            "/compare",
            headers=auth_headers,
            params={"config_a": "cfg-a", "config_b": "cfg-b"},
        )
        assert cmp_json.status_code == 200
        cmp_data = cmp_json.json()
        assert cmp_data["summary_a"]["pass_rate"] == pytest.approx(1.0)
        assert cmp_data["summary_b"]["pass_rate"] == pytest.approx(0.0)
        assert "95% Wilson" in cmp_data["markdown"]

        cmp_md = client.get(
            "/compare",
            headers=auth_headers,
            params={"config_a": "cfg-a", "config_b": "cfg-b", "format": "markdown"},
        )
        assert cmp_md.status_code == 200
        assert "# Comparison: `cfg-a` vs `cfg-b`" in cmp_md.text


def test_cli_run_show_trace_compare_five_trials_and_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tasks_dir, configs_dir = _make_task_and_configs(tmp_path)
    db_url = f"sqlite:///{(tmp_path / 'cli.db').as_posix()}"

    def fake_load_settings(db: str | None) -> Settings:
        return Settings(
            _env_file=None,
            database_url=db or db_url,
            worker_concurrency=2,
            tasks_dir=tasks_dir,
            configs_dir=configs_dir,
        )

    def fake_make_pool(
        *,
        store: ResultsStore,
        settings: Settings,
        concurrency: int | None = None,
        **_kwargs: Any,
    ) -> RunPool:
        return RunPool(
            store=store,
            settings=settings,
            concurrency=concurrency,
            llm_factory=_scripted_llm_factory,
            sandbox_factory=lambda _t, _rid: _StubSandbox(),
            grader=_deterministic_grader,
        )

    monkeypatch.setattr(cli_module, "_load_settings", fake_load_settings)
    monkeypatch.setattr(cli_module, "_make_pool", fake_make_pool)
    monkeypatch.setattr(cli_module, "cleanup_orphans", lambda run_id=None: ["deadbeef12345678"])

    runner = CliRunner()

    # 1. One command compares two configurations over 5 trials each.
    out_md = tmp_path / "comparison.md"
    cmp_res = runner.invoke(
        cli_module.app,
        [
            "compare",
            "cfg-a",
            "cfg-b",
            "--task",
            "toy-task",
            "--trials",
            "5",
            "--out",
            str(out_md),
        ],
    )
    assert cmp_res.exit_code == 0, cmp_res.output
    assert "# Comparison: `cfg-a` vs `cfg-b`" in cmp_res.output
    assert "100.0% (5/5, 95% Wilson" in cmp_res.output
    assert "0.0% (0/5, 95% Wilson" in cmp_res.output
    assert "failed_checks: 5" in cmp_res.output
    assert out_md.is_file()

    # 2. agentsphere run, show, trace.
    run_res = runner.invoke(
        cli_module.app,
        ["run", "toy-task", "--config", "cfg-a", "--trials", "1"],
    )
    assert run_res.exit_code == 0, run_res.output
    store = ResultsStore(db_url)
    try:
        all_a = store.list_runs(config_name="cfg-a")
        assert len(all_a) == 6
        sample_id = all_a[-1].id
    finally:
        store.close()

    show_res = runner.invoke(cli_module.app, ["show", sample_id])
    assert show_res.exit_code == 0, show_res.output
    assert "Status:       completed" in show_res.output
    assert "Passed:       True" in show_res.output

    trace_res = runner.invoke(cli_module.app, ["trace", sample_id])
    assert trace_res.exit_code == 0, trace_res.output
    assert "run_started" in trace_res.output
    assert "tool_call" in trace_res.output
    assert "run_finished" in trace_res.output

    # 3. agentsphere cleanup.
    clean_res = runner.invoke(cli_module.app, ["cleanup"])
    assert clean_res.exit_code == 0, clean_res.output
    assert "deadbeef1234" in clean_res.output
