"""FastMCP tool server bound to a single isolated AgentSphere Sandbox."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Literal, Protocol

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from pydantic import BaseModel

from agentsphere.models import DEFAULT_TOOLS, ExecResult
from agentsphere.sandbox import (
    MAX_STREAM_BYTES,
    WORKSPACE_ROOT,
    PathEscapeError,
    SandboxError,
)

MAX_WRITE_BYTES = 1024 * 1024  # 1 MiB per write_file call
MAX_LIST_ENTRIES = 200
_FILE_OP_TIMEOUT_S = 10

_READ_FILE_SCRIPT = "\n".join(
    [
        "import os, sys",
        "path = sys.argv[1]",
        "limit = int(sys.argv[2])",
        "if not os.path.exists(path):",
        "    sys.stderr.write(f'File not found: {path}')",
        "    sys.exit(2)",
        "if os.path.isdir(path):",
        "    sys.stderr.write(f'Path is a directory, not a file: {path}')",
        "    sys.exit(3)",
        "if not os.path.isfile(path):",
        "    sys.stderr.write(f'Path is not a regular file: {path}')",
        "    sys.exit(4)",
        "with open(path, 'rb') as f:",
        "    data = f.read(limit + 1)",
        "sys.stdout.buffer.write(data)",
    ]
)

_WRITE_FILE_SCRIPT = "\n".join(
    [
        "import os, sys",
        "root = os.path.realpath(sys.argv[1])",
        "target = os.path.realpath(sys.argv[2])",
        "if not target.startswith(root + os.sep):",
        "    sys.stderr.write(f'Path resolves outside workspace: {target}')",
        "    sys.exit(3)",
        "if os.path.isdir(target):",
        "    sys.stderr.write(f'Path is a directory: {target}')",
        "    sys.exit(4)",
        "parent = os.path.dirname(target)",
        "os.makedirs(parent, exist_ok=True)",
        "real_parent = os.path.realpath(parent)",
        "if not (real_parent == root or real_parent.startswith(root + os.sep)):",
        "    sys.stderr.write(f'Parent resolves outside workspace: {parent}')",
        "    sys.exit(3)",
        "data = sys.stdin.buffer.read()",
        "with open(target, 'wb') as f:",
        "    f.write(data)",
        "sys.stdout.write(str(len(data)))",
    ]
)

_LIST_FILES_SCRIPT = "\n".join(
    [
        "import json, os, sys",
        "target = sys.argv[1]",
        "max_entries = int(sys.argv[2])",
        "if not os.path.exists(target):",
        "    sys.stderr.write(f'Path not found: {target}')",
        "    sys.exit(2)",
        "if not os.path.isdir(target):",
        "    sys.stderr.write(f'Path is not a directory: {target}')",
        "    sys.exit(3)",
        "entries = []",
        "with os.scandir(target) as it:",
        "    items = sorted(it, key=lambda e: e.name)",
        "    for entry in items[:max_entries]:",
        "        st = entry.stat(follow_symlinks=False)",
        "        if entry.is_symlink():",
        "            etype = 'symlink'",
        "        elif entry.is_dir(follow_symlinks=False):",
        "            etype = 'dir'",
        "        elif entry.is_file(follow_symlinks=False):",
        "            etype = 'file'",
        "        else:",
        "            etype = 'other'",
        "        entries.append({'name': entry.name, 'type': etype, 'size': int(st.st_size)})",
        "sys.stdout.write(json.dumps(entries))",
    ]
)


class SandboxLike(Protocol):
    """Narrow Sandbox interface consumed by the MCP tool server."""

    def exec(
        self,
        argv: list[str],
        timeout_s: int,
        stdin: bytes | None = None,
    ) -> ExecResult: ...

    def resolve_workspace_path(self, path: str, *, timeout_s: int = 5) -> str: ...


class RunCommandOutput(BaseModel):
    """Structured result of the run_command MCP tool."""

    exit_code: int
    stdout: str
    stderr: str
    truncated: bool


class ReadFileOutput(BaseModel):
    """Structured result of the read_file MCP tool."""

    content: str
    truncated: bool


class WriteFileOutput(BaseModel):
    """Structured result of the write_file MCP tool."""

    bytes_written: int


class FileEntry(BaseModel):
    """Metadata for a single directory entry returned by list_files."""

    name: str
    type: Literal["file", "dir", "symlink", "other"]
    size: int


class ListFilesOutput(BaseModel):
    """Structured result of the list_files MCP tool."""

    entries: list[FileEntry]


def _resolve_or_raise(sandbox: SandboxLike, path: str) -> str:
    try:
        return sandbox.resolve_workspace_path(path, timeout_s=_FILE_OP_TIMEOUT_S)
    except PathEscapeError as exc:
        raise ToolError(str(exc)) from exc
    except SandboxError as exc:
        raise ToolError(f"Sandbox error resolving path {path!r}: {exc}") from exc


def create_tool_server(
    sandbox: SandboxLike,
    *,
    max_command_timeout_s: int = 30,
    allowed_tools: Sequence[str] | None = None,
    name: str = "agentsphere-sandbox",
) -> FastMCP:
    """Create a FastMCP server bound exclusively to one Sandbox instance.

    The LLM never receives or supplies a container ID; every tool operates only on
    the bound sandbox and enforces /workspace path confinement inside the container.
    """
    if max_command_timeout_s < 1:
        msg = "max_command_timeout_s must be at least 1"
        raise ValueError(msg)

    valid_tools = frozenset(DEFAULT_TOOLS)
    enabled = set(DEFAULT_TOOLS) if allowed_tools is None else set(allowed_tools)
    unknown = enabled - valid_tools
    if unknown:
        msg = f"Unknown tool name(s): {', '.join(sorted(unknown))}"
        raise ValueError(msg)

    mcp = FastMCP(name=name, mask_error_details=False)

    if "run_command" in enabled:

        @mcp.tool()
        def run_command(command: str, timeout_s: int = max_command_timeout_s) -> RunCommandOutput:
            """Run a shell command inside /workspace in the sandbox container.

            Args:
                command: Shell command string to execute with /bin/sh -c.
                timeout_s: Maximum execution time in seconds (clamped to task limit).
            """
            if not command.strip():
                raise ToolError("command must not be empty")
            if timeout_s < 1:
                raise ToolError("timeout_s must be at least 1 second")

            effective_timeout = min(timeout_s, max_command_timeout_s)
            try:
                res = sandbox.exec(["sh", "-c", command], timeout_s=effective_timeout)
            except (SandboxError, ValueError) as exc:
                raise ToolError(f"Failed to run command: {exc}") from exc

            return RunCommandOutput(
                exit_code=res.exit_code,
                stdout=res.stdout,
                stderr=res.stderr,
                truncated=res.truncated,
            )

    if "read_file" in enabled:

        @mcp.tool()
        def read_file(path: str) -> ReadFileOutput:
            """Read a UTF-8 text file inside /workspace (capped at 16 KB).

            Args:
                path: File path relative to /workspace or absolute inside /workspace.
            """
            resolved = _resolve_or_raise(sandbox, path)
            try:
                res = sandbox.exec(
                    [
                        "python3",
                        "-I",
                        "-c",
                        _READ_FILE_SCRIPT,
                        resolved,
                        str(MAX_STREAM_BYTES),
                    ],
                    timeout_s=_FILE_OP_TIMEOUT_S,
                )
            except SandboxError as exc:
                raise ToolError(f"Failed to read file {path!r}: {exc}") from exc

            if res.exit_code != 0:
                detail = res.stderr.strip() or f"exit code {res.exit_code}"
                raise ToolError(detail)

            return ReadFileOutput(content=res.stdout, truncated=res.truncated)

    if "write_file" in enabled:

        @mcp.tool()
        def write_file(path: str, content: str) -> WriteFileOutput:
            """Write UTF-8 text to a file inside /workspace, creating parent directories.

            Args:
                path: File path relative to /workspace or absolute inside /workspace.
                content: Text content to write.
            """
            resolved = _resolve_or_raise(sandbox, path)
            if resolved == WORKSPACE_ROOT:
                raise ToolError("Cannot overwrite the /workspace directory itself")

            data = content.encode("utf-8")
            if len(data) > MAX_WRITE_BYTES:
                raise ToolError(
                    f"Content size ({len(data)} bytes) exceeds limit ({MAX_WRITE_BYTES} bytes)"
                )

            try:
                res = sandbox.exec(
                    [
                        "python3",
                        "-I",
                        "-c",
                        _WRITE_FILE_SCRIPT,
                        WORKSPACE_ROOT,
                        resolved,
                    ],
                    timeout_s=_FILE_OP_TIMEOUT_S,
                    stdin=data,
                )
            except SandboxError as exc:
                raise ToolError(f"Failed to write file {path!r}: {exc}") from exc

            if res.exit_code != 0:
                detail = res.stderr.strip() or f"exit code {res.exit_code}"
                raise ToolError(detail)

            return WriteFileOutput(bytes_written=len(data))

    if "list_files" in enabled:

        @mcp.tool()
        def list_files(path: str = WORKSPACE_ROOT) -> ListFilesOutput:
            """List files and directories inside a /workspace directory.

            Args:
                path: Directory path inside /workspace (defaults to /workspace).
            """
            resolved = _resolve_or_raise(sandbox, path)
            try:
                res = sandbox.exec(
                    [
                        "python3",
                        "-I",
                        "-c",
                        _LIST_FILES_SCRIPT,
                        resolved,
                        str(MAX_LIST_ENTRIES),
                    ],
                    timeout_s=_FILE_OP_TIMEOUT_S,
                )
            except SandboxError as exc:
                raise ToolError(f"Failed to list files in {path!r}: {exc}") from exc

            if res.exit_code != 0:
                detail = res.stderr.strip() or f"exit code {res.exit_code}"
                raise ToolError(detail)

            try:
                raw_entries = json.loads(res.stdout)
                entries = [FileEntry.model_validate(item) for item in raw_entries]
            except (json.JSONDecodeError, ValueError) as exc:
                raise ToolError(f"Failed to parse directory listing for {path!r}: {exc}") from exc

            return ListFilesOutput(entries=entries)

    return mcp
