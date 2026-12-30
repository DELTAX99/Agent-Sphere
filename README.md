# AgentSphere

A sandboxed evaluation platform for LLM agents. AgentSphere runs an LLM agent on YAML-defined tasks inside isolated Docker containers, exposes tools over the Model Context Protocol (MCP), records live telemetry to SQLite, grades the exported workspace in a fresh container with hidden checks, and compares two agent configurations over repeated trials.

## The problem

An agent claiming it finished a task is not evidence that it solved it — and a single lucky run is not a benchmark. AgentSphere answers one concrete question: **how reliably, quickly, and cheaply does a given agent setup solve a set of tasks?**

## Features (version 1)

- **15 benchmark tasks** in YAML across bug fixing, data processing, and file/CLI work
- **Per-run locked-down Docker sandboxes** (`network_mode="none"`, `read_only=True`, non-root `1000:1000`, dropped capabilities, memory/CPU/PID limits, `tmpfs` mounts, optional gVisor `runsc`)
- **FastMCP 4.x tool server** (`run_command`, `read_file`, `write_file`, `list_files`) bound per sandbox with in-container symlink resolution
- **Live SQLite telemetry** via SQLAlchemy (WAL mode, commit-per-event crash durability, automatic API-key redaction, optional OpenTelemetry span export)
- **Fresh-container grading** with hidden checks (`command`, `file_exists`, `file_contains`, `output_equals`) that run agent code in isolated subprocesses and never unpack untrusted archives on the host
- **Multi-trial comparison** with pass rates, trial counts, 95% Wilson confidence intervals, median/p95 latency, mean steps, tokens, cost per passed task, and failure breakdowns
- **Typer CLI** and **token-authenticated FastAPI REST API** (loopback-only, bounded worker pool)

## Architecture

```mermaid
flowchart LR
    U[CLI / REST API] --> R[Agent runner]
    R <--> L[LLM provider adapter]
    R <--> M[FastMCP tool server]
    M -->|docker exec| S[Task sandbox, no network]
    S -->|tar stream| G[Grader, fresh container]
    R --> D[(SQLite traces & scores)]
    M --> D
    G --> D
```

The agent loop, budgets, and API keys stay on the host. Only tool commands run inside the container. After the agent stops, `/workspace` is exported as an in-memory tar stream directly into a fresh grader container before hidden checks are loaded into `/grader`.

## Tech stack

Python 3.12+, [uv](https://docs.astral.sh/uv/), FastMCP 4.2.11, Docker SDK for Python 7.2.0, FastAPI, Typer, Pydantic v2, SQLAlchemy + SQLite, pytest, ruff, mypy, GitHub Actions.

## 5-minute quickstart

Requirements: **Docker Engine** (running), **Python 3.12+**, and **[uv](https://docs.astral.sh/uv/)**.

```bash
git clone https://github.com/DELTAX99/Agent-Sphere.git agentsphere
cd agentsphere
uv sync --dev
docker build -f docker/sandbox.Dockerfile -t agentsphere-sandbox:py312 .
```

### 1. Run the zero-API-key demo (scripted end-to-end run + grading)

```bash
uv run pytest tests/integration/test_scripted_run.py -v
```

### 2. Run a live model evaluation and compare two configurations

Copy `.env.example` to `.env`, set `AGENTSPHERE_LLM_API_KEY` (e.g., a free Google AI Studio key for `gemini-3.5-flash-lite`), and run:

```bash
cp .env.example .env
uv run agentsphere run fix-off-by-one --config gemini-baseline --trials 1
uv run agentsphere show <run-id>
uv run agentsphere trace <run-id>
uv run agentsphere compare gemini-baseline gemini-step-by-step --task fix-off-by-one --trials 5 --concurrency 1
```

Clean up any orphaned containers (if a process was hard-killed mid-run):

```bash
uv run agentsphere cleanup
```

### 3. Start the local REST API (loopback only, Bearer token required)

Set `AGENTSPHERE_API_TOKEN` in `.env`, then start Uvicorn bound strictly to `127.0.0.1`:

```bash
uv run uvicorn agentsphere.api.app:app --host 127.0.0.1 --port 8000
```

Endpoints (all require `Authorization: Bearer <AGENTSPHERE_API_TOKEN>`):

| Endpoint | CLI equivalent | Purpose |
| --- | --- | --- |
| `POST /runs` | `agentsphere run TASK --config C --trials N` | Queue trials in worker pool |
| `GET /runs/{id}` | `agentsphere show RUN` | Status, score, tokens, cost, checks |
| `GET /runs/{id}/events` | `agentsphere trace RUN` | Full ordered telemetry trace |
| `GET /compare` | `agentsphere compare A B` | Side-by-side metrics & Markdown |

## Task suite (15 tasks)

- **Bug fixing (5):** `fix-off-by-one`, `fix-lru-cache`, `fix-interval-merge`, `fix-rate-limiter`, `fix-semver-sort`
- **Data processing (5):** `csv-revenue-summary`, `json-dedupe-merge`, `csv-anomaly-detector`, `jsonl-session-stats`, `yaml-inventory-reconcile`
- **File work & CLI tools (5):** `log-error-extractor`, `config-env-migrator`, `markdown-toc-generator`, `tree-duplicate-finder`, `template-renderer`

## How to add a task

Create `tasks/<task_id>/` containing:
- `task.yaml` — prompt, image, limits, and checks (`command`, `file_exists`, `file_contains`, `output_equals`)
- `files/` — starting files copied into `/workspace` before the agent starts
- `checks/` — hidden grading scripts loaded into `/grader` only inside the fresh grader container

```yaml
id: fix-off-by-one
prompt: "The tests in /workspace fail. Fix the bug in /workspace/app.py."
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
  - type: file_contains
    path: /workspace/app.py
    text: "def paginate"
```

Always invoke untrusted workspace code from `/grader/check.py` as an isolated subprocess (`python -I ...`) rather than importing it in-process, so agent code cannot tamper with the grader.

## Benchmark results

Measured live on **2026-12-30** using `gemini-3.5-flash-lite` (pricing from `configs/prices.yaml`: $0.30 / 1M input tokens, $2.50 / 1M output tokens) comparing two prompt configurations — `configs/gemini-baseline.yaml` vs. `configs/gemini-step-by-step.yaml` — across **30 total runs** (3 representative tasks spanning bug fixing, data processing, and file/CLI work × 5 trials each × 2 configs, `--concurrency 1`, `0` infrastructure errors):

### Overall summary (30 live runs)

| Metric | `gemini-baseline` | `gemini-step-by-step` |
| --- | --- | --- |
| Pass rate (95% Wilson CI) | 86.7% (13/15, 95% Wilson [62.1%, 96.3%]) | 100.0% (15/15, 95% Wilson [79.6%, 100.0%]) |
| Valid trials / Total runs | 15 / 15 | 15 / 15 |
| Infra errors (excluded) | 0 | 0 |
| Median duration (s) | 40.25 | 40.34 |
| p95 duration (s) | 64.29 | 61.17 |
| Mean steps | 9.00 | 8.13 |
| Mean tokens (in / out) | 11048 / 635 | 9139 / 573 |
| Total cost (USD) | $0.073529 | $0.062620 |
| Cost per passed task | $0.005656 | $0.004175 |
| Failure reasons | `step_limit: 2` | none |

### Per-task breakdown (5 trials per task per config)

| Task | Category | `gemini-baseline` | `gemini-step-by-step` |
| --- | --- | --- | --- |
| `fix-off-by-one` | Bug fixing | 100.0% (5/5, 95% Wilson [56.6%, 100.0%]) | 100.0% (5/5, 95% Wilson [56.6%, 100.0%]) |
| `csv-revenue-summary` | Data processing | 100.0% (5/5, 95% Wilson [56.6%, 100.0%]) | 100.0% (5/5, 95% Wilson [56.6%, 100.0%]) |
| `log-error-extractor` | File/CLI work | 60.0% (3/5, 95% Wilson [23.1%, 88.2%]) | 100.0% (5/5, 95% Wilson [56.6%, 100.0%]) |

**Takeaway:** The structured read-plan-edit-verify prompt (`gemini-step-by-step`) eliminated both `step_limit` failures on `log-error-extractor` and lowered cost per solved task by **26%** ($0.004175 vs. $0.005656) while keeping median latency essentially unchanged (40.34 s vs. 40.25 s). Because the 95% Wilson intervals overlap at 5 trials per task, larger trial counts across all 15 tasks are needed to establish high statistical significance on pass-rate deltas.

## Threat model and known limits

AgentSphere treats everything an LLM writes or executes as hostile:

| Threat | Control | Verified by |
| --- | --- | --- |
| Data exfiltration / C2 | `network_mode="none"`, no host env vars or API keys inside containers | `tests/security/test_sandbox_security.py` |
| Filesystem tampering | `read_only=True`, non-root `1000:1000`, `cap_drop=["ALL"]`, `no-new-privileges`, `tmpfs` only for `/workspace`, `/tmp`, `/grader` | `tests/security/test_sandbox_security.py` |
| Fork bombs & zombie floods | `pids_limit=128`, `init=True` (tini) | `tests/security/test_sandbox_security.py` |
| Memory / CPU exhaustion | `mem_limit="512m"`, `memswap_limit="512m"`, `nano_cpus=1_000_000_000` | `tests/security/test_sandbox_security.py` |
| Hanging commands | GNU `timeout -k 2` + host watchdog container kill | `tests/security/test_sandbox_security.py` & `tests/unit/test_sandbox_unit.py` |
| Host RAM exhaustion from huge output | Streaming 16 KB cap per stream (stdout & stderr) while reading | `tests/security/test_sandbox_security.py` |
| Path traversal & symlink escape | In-container `python3 -I` + `os.path.realpath` check, `followlinks=False` tar export | `tests/security/test_sandbox_security.py` & `tests/integration/test_mcp_tools.py` |
| Grader tampering | Fresh grader container, hidden checks added after `/workspace`, subprocess execution | `tests/integration/test_grader_and_tasks.py` |
| Unauthorized host Docker control | API restricted to loopback (`127.0.0.1`) + fail-closed Bearer token (`hmac.compare_digest`) | `tests/unit/test_config.py` & `tests/unit/test_api_and_cli.py` |

**Known limits:**
- Standard Docker containers share the host Linux kernel; a kernel vulnerability can break container isolation. For stronger isolation on Linux hosts, install [gVisor](https://gvisor.dev/) and set `AGENTSPHERE_DOCKER_RUNTIME=runsc`.
- Version 1 is designed for single-user local benchmarking. Do not expose the REST API to untrusted networks or use it as a multi-tenant public execution service.

## Tests

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests
uv run pytest tests/unit
uv run pytest tests/integration
uv run pytest tests/security
```

## Roadmap

- [x] M0: Project setup and CI
- [x] M1: Sandbox and security tests
- [x] M2: MCP tools
- [x] M3: Agent runner
- [x] M4: Telemetry and storage
- [x] M5: Evaluator and first tasks
- [x] M6: Real model provider
- [x] M7: API, CLI and comparison
- [x] M8: Full task set, results and docs

## Author

Sai Vaishno
