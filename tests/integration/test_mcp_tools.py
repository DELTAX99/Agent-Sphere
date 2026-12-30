"""Live Docker integration tests for the FastMCP tool server via in-memory Client."""

from __future__ import annotations

import uuid

import docker
import pytest
from fastmcp import Client

from agentsphere.sandbox import MAX_STREAM_BYTES, SANDBOX_LABEL, Sandbox
from agentsphere.tools import create_tool_server

SANDBOX_IMAGE = "agentsphere-sandbox:py312"


def _list_labeled_containers(run_id: str) -> list[str]:
    client = docker.from_env()
    try:
        containers = client.containers.list(
            all=True,
            filters={"label": f"{SANDBOX_LABEL}={run_id}"},
        )
        return [str(c.id) for c in containers]
    finally:
        client.close()


@pytest.mark.anyio
async def test_mcp_client_can_write_list_run_and_read_script() -> None:
    run_id = f"mcp-flow-{uuid.uuid4().hex[:8]}"
    script_source = (
        "from pathlib import Path\n"
        "Path('/workspace/out/result.txt').parent.mkdir(parents=True, exist_ok=True)\n"
        "Path('/workspace/out/result.txt').write_text('answer=42\\n', encoding='utf-8')\n"
        "print('script-done')\n"
    )

    with Sandbox(SANDBOX_IMAGE, run_id=run_id) as sb:
        mcp = create_tool_server(sb, max_command_timeout_s=15)

        async with Client(mcp) as client:
            written = await client.call_tool(
                "write_file",
                {"path": "scripts/solve.py", "content": script_source},
            )
            assert written.is_error is False
            assert written.structured_content == {
                "bytes_written": len(script_source.encode("utf-8"))
            }

            listing = await client.call_tool("list_files", {"path": "scripts"})
            assert listing.is_error is False
            assert listing.structured_content == {
                "entries": [
                    {
                        "name": "solve.py",
                        "type": "file",
                        "size": len(script_source.encode("utf-8")),
                    }
                ]
            }

            ran = await client.call_tool(
                "run_command",
                {"command": "python3 /workspace/scripts/solve.py", "timeout_s": 10},
            )
            assert ran.is_error is False
            assert ran.structured_content == {
                "exit_code": 0,
                "stdout": "script-done\n",
                "stderr": "",
                "truncated": False,
            }

            read_back = await client.call_tool("read_file", {"path": "out/result.txt"})
            assert read_back.is_error is False
            assert read_back.structured_content == {
                "content": "answer=42\n",
                "truncated": False,
            }

    assert _list_labeled_containers(run_id) == []


@pytest.mark.anyio
async def test_mcp_tools_reject_path_escapes_and_symlinks_with_readable_errors() -> None:
    run_id = f"mcp-escape-{uuid.uuid4().hex[:8]}"

    with Sandbox(SANDBOX_IMAGE, run_id=run_id) as sb:
        mcp = create_tool_server(sb)

        async with Client(mcp) as client:
            # Plant hostile symlinks inside /workspace pointing to /etc/passwd and /tmp.
            setup = await client.call_tool(
                "run_command",
                {
                    "command": (
                        "ln -s /etc/passwd /workspace/link_passwd && ln -s /tmp /workspace/link_tmp"
                    ),
                    "timeout_s": 5,
                },
            )
            assert setup.is_error is False

            for bad_path in (
                "/etc/passwd",
                "../etc/passwd",
                "/workspace/link_passwd",
                "link_passwd",
                "link_tmp/secret.txt",
            ):
                read_err = await client.call_tool(
                    "read_file", {"path": bad_path}, raise_on_error=False
                )
                assert read_err.is_error is True

                write_err = await client.call_tool(
                    "write_file",
                    {"path": bad_path, "content": "pwn"},
                    raise_on_error=False,
                )
                assert write_err.is_error is True

            list_err = await client.call_tool(
                "list_files", {"path": "/workspace/link_tmp"}, raise_on_error=False
            )
            assert list_err.is_error is True

            # Verify missing file also returns a readable error and leaves session usable.
            missing = await client.call_tool(
                "read_file", {"path": "does-not-exist.txt"}, raise_on_error=False
            )
            assert missing.is_error is True
            msg = " ".join(getattr(block, "text", "") for block in missing.content)
            assert "not found" in msg.lower()

    assert _list_labeled_containers(run_id) == []


@pytest.mark.anyio
async def test_read_file_caps_large_files_at_16kb() -> None:
    run_id = f"mcp-cap-{uuid.uuid4().hex[:8]}"
    large_content = "X" * (MAX_STREAM_BYTES + 4096)

    with Sandbox(SANDBOX_IMAGE, run_id=run_id) as sb:
        mcp = create_tool_server(sb)

        async with Client(mcp) as client:
            written = await client.call_tool(
                "write_file",
                {"path": "big.txt", "content": large_content},
            )
            assert written.is_error is False

            read_back = await client.call_tool("read_file", {"path": "big.txt"})
            assert read_back.is_error is False
            data = read_back.structured_content
            assert data is not None
            assert data["truncated"] is True
            assert len(data["content"].encode("utf-8")) == MAX_STREAM_BYTES

    assert _list_labeled_containers(run_id) == []
