# AgentSphere

A sandboxed evaluation platform for LLM agents. AgentSphere runs an agent on a task inside an isolated Docker container, records every step, and scores the result with automatic checks.

> **Status: in development.** This README describes the version 1 design. Commands and features work only once their milestone in the roadmap is ticked.

## Why

An agent saying it finished a task does not mean it did. AgentSphere answers one question: how reliably, quickly and cheaply does an agent setup solve a set of tasks?

## Features (version 1)

- Tasks defined in YAML, each run in a fresh, locked-down container
- Agent tools served through the Model Context Protocol (MCP) with FastMCP
- Traces of model calls, tool calls, timings, tokens and errors
- Grading in a separate container with hidden checks
- Comparison of two agent configurations over repeated trials
- Command line interface and REST API

## Architecture

```mermaid
flowchart LR
    U[CLI / REST API] --> R[Agent runner]
    R <--> L[LLM provider]
    R <--> M[FastMCP tool server]
    M -->|docker exec| S[Task sandbox, no network]
    S -->|export workspace| G[Grader, fresh container]
    R --> D[(Results and traces)]
    M --> D
    G --> D
```

The agent loop and API keys stay on the host. Only the agent's tool actions run inside the sandbox.

## Tech stack

Python 3.12+, uv, FastMCP 4.x, Docker SDK for Python, FastAPI, Typer, Pydantic v2, SQLAlchemy with SQLite, pytest, ruff, mypy.

## Quickstart

Requirements: Docker Engine, Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone <your-repo-url> agentsphere
cd agentsphere
uv sync
docker build -f docker/sandbox.Dockerfile -t agentsphere-sandbox:py312 .
cp .env.example .env   # add your model provider API key
```

Run a task and inspect it:

```bash
uv run agentsphere run fix-off-by-one --config configs/baseline.yaml --trials 5
uv run agentsphere show <run-id>
uv run agentsphere trace <run-id>
uv run agentsphere compare <config-a> <config-b>
```

Start the API, bound to your machine only:

```bash
uv run uvicorn agentsphere.api.app:app --host 127.0.0.1 --port 8000
```

## Adding a task

Create `tasks/<task_id>/` with `task.yaml`, a `files/` folder for the starting workspace and a `checks/` folder for the hidden checks.

```yaml
id: fix-off-by-one
prompt: "The tests in /workspace fail. Fix the bug."
image: agentsphere-sandbox:py312
files: files/
limits:
  max_steps: 15
  wall_seconds: 180
  command_seconds: 30
  max_tokens: 50000
checks:
  - type: command
    run: python -I /grader/check.py
    expect_exit: 0
```

## Security model

Each sandbox runs as a non-root user with no network, a read-only root filesystem, all Linux capabilities dropped, `no-new-privileges`, and limits on memory, CPU and processes.

**Limits:** containers share the host kernel, so this is not a complete security boundary. Do not expose the API publicly or treat it as safe for hostile multi-user workloads.

## Tests

```bash
uv run pytest
```

## Results

No benchmark results yet. They will be added after the first full run, with trial counts and confidence intervals.

## Roadmap

- [x] M0: Project setup and CI
- [ ] M1: Sandbox and security tests
- [ ] M2: MCP tools
- [ ] M3: Agent runner
- [ ] M4: Telemetry and storage
- [ ] M5: Evaluator and first tasks
- [ ] M6: Real model provider
- [ ] M7: API, CLI and comparison
- [ ] M8: Full task set, results and docs

## Author

Sai Vaishno
