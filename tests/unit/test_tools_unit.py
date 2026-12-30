"""Unit tests for the FastMCP tool server using an in-memory Client and fake Sandbox."""

from __future__ import annotations

import json

import pytest
from fastmcp import Client

from agentsphere.models import ExecResult
from agentsphere.sandbox import PathEscapeError, SandboxError
from agentsphere.tools import create_tool_server


class _FakeSandbox:
    def __init__(self) -> None:
        self.calls: list[tuple[list[str], int, bytes | None]] = []
        self.next_result = ExecResult(exit_code=0, stdout="", stderr="", truncated=False)
        self.fail_resolve_with: Exception | None = None
        self.fail_exec_with: Exception | None = None

    def resolve_workspace_path(self, path: str, *, timeout_s: int = 5) -> str:
        _ = timeout_s
        if self.fail_resolve_with is not None:
            raise self.fail_resolve_with
        if path.startswith("/workspace"):
            return path
        return f"/workspace/{path}"

    def exec(
        self,
        argv: list[str],
        timeout_s: int,
        stdin: bytes | None = None,
    ) -> ExecResult:
        self.calls.append((argv, timeout_s, stdin))
        if self.fail_exec_with is not None:
            raise self.fail_exec_with
        return self.next_result


@pytest.mark.anyio
async def test_server_exposes_four_tools_without_container_id_parameter() -> None:
    mcp = create_tool_server(_FakeSandbox())

    async with Client(mcp) as client:
        tools = await client.list_tools()

    names = {t.name for t in tools}
    assert names == {"run_command", "read_file", "write_file", "list_files"}
    for tool in tools:
        props = (tool.input_schema or {}).get("properties", {})
        assert "container_id" not in props
        assert "sandbox" not in props


@pytest.mark.anyio
async def test_allowed_tools_filters_registered_tools() -> None:
    mcp = create_tool_server(_FakeSandbox(), allowed_tools=["read_file", "list_files"])

    async with Client(mcp) as client:
        tools = await client.list_tools()

    assert {t.name for t in tools} == {"read_file", "list_files"}


def test_create_tool_server_rejects_unknown_tool_and_bad_timeout() -> None:
    with pytest.raises(ValueError, match="Unknown tool"):
        create_tool_server(_FakeSandbox(), allowed_tools=["delete_host"])

    with pytest.raises(ValueError, match="max_command_timeout_s"):
        create_tool_server(_FakeSandbox(), max_command_timeout_s=0)


@pytest.mark.anyio
async def test_run_command_clamps_timeout_and_returns_structured_output() -> None:
    sb = _FakeSandbox()
    sb.next_result = ExecResult(exit_code=0, stdout="hi\n", stderr="", truncated=False)
    mcp = create_tool_server(sb, max_command_timeout_s=12)

    async with Client(mcp) as client:
        res = await client.call_tool("run_command", {"command": "echo hi", "timeout_s": 999})

    assert res.is_error is False
    assert sb.calls[0][0] == ["sh", "-c", "echo hi"]
    assert sb.calls[0][1] == 12
    assert res.structured_content == {
        "exit_code": 0,
        "stdout": "hi\n",
        "stderr": "",
        "truncated": False,
    }


@pytest.mark.anyio
async def test_path_escape_and_sandbox_errors_return_readable_tool_errors() -> None:
    sb = _FakeSandbox()
    sb.fail_resolve_with = PathEscapeError("Path '../etc/passwd' resolves outside /workspace")
    mcp = create_tool_server(sb)

    async with Client(mcp) as client:
        res = await client.call_tool("read_file", {"path": "../etc/passwd"}, raise_on_error=False)
        assert res.is_error is True
        text = " ".join(getattr(block, "text", "") for block in res.content)
        assert "outside /workspace" in text

        # Server remains healthy for subsequent calls after a tool error.
        sb.fail_resolve_with = None
        sb.next_result = ExecResult(
            exit_code=0,
            stdout=json.dumps([{"name": "app.py", "type": "file", "size": 42}]),
        )
        ok = await client.call_tool("list_files", {"path": "/workspace"})
        assert ok.is_error is False
        assert ok.structured_content == {
            "entries": [{"name": "app.py", "type": "file", "size": 42}]
        }


@pytest.mark.anyio
async def test_write_file_rejects_workspace_root_and_empty_command() -> None:
    sb = _FakeSandbox()
    mcp = create_tool_server(sb)

    async with Client(mcp) as client:
        bad_write = await client.call_tool(
            "write_file",
            {"path": "/workspace", "content": "nope"},
            raise_on_error=False,
        )
        assert bad_write.is_error is True

        bad_cmd = await client.call_tool(
            "run_command",
            {"command": "   "},
            raise_on_error=False,
        )
        assert bad_cmd.is_error is True

        sb.fail_exec_with = SandboxError("daemon unavailable")
        err = await client.call_tool(
            "run_command",
            {"command": "echo 1"},
            raise_on_error=False,
        )
        assert err.is_error is True
