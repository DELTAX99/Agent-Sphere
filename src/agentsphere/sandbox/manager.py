"""Docker sandbox lifecycle, bounded command execution, and orphan cleanup."""

from __future__ import annotations

import contextlib
import io
import os
import tarfile
import threading
import time
import uuid
from pathlib import Path
from types import TracebackType
from typing import Any

import docker
from docker import DockerClient
from docker.errors import APIError, NotFound
from docker.utils import socket as docker_socket

from agentsphere.models import ExecResult

SANDBOX_LABEL = "agentsphere.run_id"
WORKSPACE_ROOT = "/workspace"
MAX_STREAM_BYTES = 16 * 1024
MAX_ARCHIVE_BYTES = 64 * 1024 * 1024
HOST_TIMEOUT_GRACE_S = 5.0
_TIMEOUT_KILL_AFTER_S = 2

_STDIN_FEEDER_SCRIPT = "\n".join(
    [
        "import subprocess, sys",
        "n = int(sys.argv[1])",
        "buf = bytearray()",
        "while len(buf) < n:",
        "    chunk = sys.stdin.buffer.read(n - len(buf))",
        "    if not chunk:",
        "        break",
        "    buf.extend(chunk)",
        "proc = subprocess.run(sys.argv[2:], input=bytes(buf))",
        "sys.exit(proc.returncode)",
    ]
)

_RESOLVE_PATH_SCRIPT = "\n".join(
    [
        "import os, sys",
        "root = os.path.realpath(sys.argv[1])",
        "raw = sys.argv[2]",
        "candidate = raw if os.path.isabs(raw) else os.path.join(root, raw)",
        "real = os.path.realpath(candidate)",
        "if real == root or real.startswith(root + os.sep):",
        "    sys.stdout.write(real)",
        "    sys.exit(0)",
        "sys.stderr.write(f'Path resolves outside workspace: {real}')",
        "sys.exit(3)",
    ]
)

_EXPORT_WORKSPACE_SCRIPT = "\n".join(
    [
        "import os, sys, tarfile",
        "root = os.path.realpath(sys.argv[1])",
        "with tarfile.open(fileobj=sys.stdout.buffer, mode='w|') as tar:",
        "    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):",
        "        dirnames.sort()",
        "        filenames.sort()",
        "        kept_dirs = []",
        "        for name in dirnames:",
        "            full = os.path.join(dirpath, name)",
        "            if os.path.islink(full):",
        "                target = os.path.realpath(full)",
        "                if not (target == root or target.startswith(root + os.sep)):",
        "                    continue",
        "                tar.add(full, arcname=os.path.relpath(full, root), recursive=False)",
        "            else:",
        "                kept_dirs.append(name)",
        "                tar.add(full, arcname=os.path.relpath(full, root), recursive=False)",
        "        dirnames[:] = kept_dirs",
        "        for name in filenames:",
        "            full = os.path.join(dirpath, name)",
        "            if os.path.islink(full):",
        "                target = os.path.realpath(full)",
        "                if not (target == root or target.startswith(root + os.sep)):",
        "                    continue",
        "            tar.add(full, arcname=os.path.relpath(full, root), recursive=False)",
    ]
)

_LOAD_TAR_SCRIPT = "\n".join(
    [
        "import io, sys, tarfile",
        "dest = sys.argv[1]",
        "data = sys.stdin.buffer.read()",
        "if not data:",
        "    sys.exit(0)",
        "with tarfile.open(fileobj=io.BytesIO(data), mode='r:*') as tar:",
        "    tar.extractall(path=dest, filter='data')",
    ]
)

_ALLOWED_TAR_DESTS = frozenset({WORKSPACE_ROOT, "/grader"})


class SandboxError(RuntimeError):
    """Raised when sandbox lifecycle or command execution fails."""


class PathEscapeError(SandboxError):
    """Raised when a path resolves outside /workspace."""


def build_container_kwargs(
    *,
    image: str,
    run_id: str,
    runtime: str | None = None,
) -> dict[str, Any]:
    """Build hardened Docker container creation options matching the security spec."""
    kwargs: dict[str, Any] = {
        "image": image,
        "command": ["sleep", "infinity"],
        "detach": True,
        "init": True,
        "user": "1000:1000",
        "network_mode": "none",
        "read_only": True,
        "cap_drop": ["ALL"],
        "security_opt": ["no-new-privileges"],
        "pids_limit": 128,
        "mem_limit": "512m",
        "memswap_limit": "512m",
        "nano_cpus": 1_000_000_000,
        "tmpfs": {
            "/workspace": "rw,size=64m,uid=1000,gid=1000",
            "/tmp": "rw,size=64m",
            "/grader": "rw,size=16m,uid=1000,gid=1000",
        },
        "labels": {SANDBOX_LABEL: run_id},
    }
    if runtime is not None:
        kwargs["runtime"] = runtime
    return kwargs


def read_bounded_frames(
    sock: Any,
    *,
    max_bytes_per_stream: int = MAX_STREAM_BYTES,
) -> tuple[bytes, bytes, bool]:
    """Read Docker multiplexed non-TTY frames while capping each stream in flight.

    Remaining bytes beyond the cap are drained and discarded so host memory stays
    strictly bounded without deadlocking the container process.
    """
    stdout_buf = bytearray()
    stderr_buf = bytearray()
    truncated = False

    for stream_id, chunk in docker_socket.frames_iter_no_tty(sock):
        if not chunk:
            continue
        if isinstance(chunk, str):
            chunk = chunk.encode("utf-8", errors="replace")

        if stream_id == 1:
            remaining = max_bytes_per_stream - len(stdout_buf)
            if remaining > 0:
                stdout_buf.extend(chunk[:remaining])
            if len(chunk) > remaining:
                truncated = True
        elif stream_id == 2:
            remaining = max_bytes_per_stream - len(stderr_buf)
            if remaining > 0:
                stderr_buf.extend(chunk[:remaining])
            if len(chunk) > remaining:
                truncated = True

    return bytes(stdout_buf), bytes(stderr_buf), truncated


def _close_socket_quietly(sock: Any) -> None:
    raw = getattr(sock, "_sock", None)
    if raw is not None:
        with contextlib.suppress(Exception):
            raw.close()
    with contextlib.suppress(Exception):
        sock.close()


class Sandbox:
    """Isolated per-run Docker container with bounded exec and clean teardown."""

    def __init__(
        self,
        image: str = "agentsphere-sandbox:py312",
        *,
        run_id: str | None = None,
        runtime: str | None = None,
        client: DockerClient | None = None,
        host_timeout_grace_s: float = HOST_TIMEOUT_GRACE_S,
        max_output_bytes: int = MAX_STREAM_BYTES,
    ) -> None:
        if host_timeout_grace_s <= 0:
            msg = "host_timeout_grace_s must be positive"
            raise ValueError(msg)
        if max_output_bytes <= 0:
            msg = "max_output_bytes must be positive"
            raise ValueError(msg)

        self.image = image
        self.run_id = run_id or uuid.uuid4().hex
        self.runtime = runtime
        self._owns_client = client is None
        self._client = client
        self._host_timeout_grace_s = host_timeout_grace_s
        self._max_output_bytes = max_output_bytes
        self._container: Any | None = None
        self._image_digest: str | None = None

    @property
    def container_id(self) -> str | None:
        """Return the active Docker container ID, or None if not running."""
        if self._container is None:
            return None
        return str(self._container.id)

    @property
    def image_digest(self) -> str | None:
        """Return the resolved image ID/digest captured when the sandbox started."""
        return self._image_digest

    def __enter__(self) -> Sandbox:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.destroy()

    def _get_client(self) -> DockerClient:
        if self._client is None:
            self._client = docker.from_env()
        return self._client

    def start(self) -> None:
        """Start a fresh locked-down sandbox container."""
        if self._container is not None:
            msg = "Sandbox is already started"
            raise SandboxError(msg)

        client = self._get_client()
        kwargs = build_container_kwargs(
            image=self.image,
            run_id=self.run_id,
            runtime=self.runtime,
        )
        container = client.containers.run(**kwargs)
        self._container = container

        image_obj = getattr(container, "image", None)
        repo_digests = getattr(getattr(image_obj, "attrs", None), "get", lambda *_: None)(
            "RepoDigests"
        )
        if isinstance(repo_digests, list) and repo_digests:
            self._image_digest = str(repo_digests[0])
        elif image_obj is not None and getattr(image_obj, "id", None):
            self._image_digest = str(image_obj.id)

    def exec(
        self,
        argv: list[str],
        timeout_s: int,
        stdin: bytes | None = None,
    ) -> ExecResult:
        """Execute argv inside the sandbox with timeout, optional stdin, and 16 KB stream caps."""
        if not argv:
            msg = "argv must not be empty"
            raise ValueError(msg)
        if timeout_s < 1:
            msg = "timeout_s must be at least 1 second"
            raise ValueError(msg)

        if stdin is not None:
            wrapped_argv = [
                "timeout",
                "-k",
                str(_TIMEOUT_KILL_AFTER_S),
                str(timeout_s),
                "python3",
                "-I",
                "-c",
                _STDIN_FEEDER_SCRIPT,
                str(len(stdin)),
                *argv,
            ]
        else:
            wrapped_argv = [
                "timeout",
                "-k",
                str(_TIMEOUT_KILL_AFTER_S),
                str(timeout_s),
                *argv,
            ]

        stdout_bytes, stderr_bytes, truncated, exit_code, timed_out, duration_ms = self._exec_raw(
            wrapped_argv,
            timeout_s=timeout_s,
            stdin=stdin,
            max_bytes_per_stream=self._max_output_bytes,
        )

        return ExecResult(
            exit_code=exit_code,
            stdout=stdout_bytes.decode("utf-8", errors="replace"),
            stderr=stderr_bytes.decode("utf-8", errors="replace"),
            truncated=truncated,
            timed_out=timed_out,
            duration_ms=duration_ms,
        )

    def resolve_workspace_path(self, path: str, *, timeout_s: int = 5) -> str:
        """Resolve a path (including symlinks) inside the container and enforce /workspace."""
        if not path or "\x00" in path:
            msg = f"Invalid workspace path: {path!r}"
            raise PathEscapeError(msg)

        result = self.exec(
            ["python3", "-I", "-c", _RESOLVE_PATH_SCRIPT, WORKSPACE_ROOT, path],
            timeout_s=timeout_s,
        )
        if result.exit_code != 0:
            detail = result.stderr.strip() or f"exit code {result.exit_code}"
            msg = f"Path {path!r} rejected: {detail}"
            raise PathEscapeError(msg)
        return result.stdout

    def export_workspace(self, *, timeout_s: int = 30) -> bytes:
        """Export /workspace from the live tmpfs mount as an in-memory tar byte stream.

        Symlinks whose resolved target escapes /workspace are omitted so they cannot
        leak host or container files into the grader.
        """
        cmd = [
            "timeout",
            "-k",
            str(_TIMEOUT_KILL_AFTER_S),
            str(timeout_s),
            "python3",
            "-I",
            "-c",
            _EXPORT_WORKSPACE_SCRIPT,
            WORKSPACE_ROOT,
        ]
        stdout_bytes, stderr_bytes, truncated, exit_code, timed_out, _ = self._exec_raw(
            cmd,
            timeout_s=timeout_s,
            stdin=None,
            max_bytes_per_stream=MAX_ARCHIVE_BYTES,
        )
        if timed_out:
            msg = "Timed out exporting /workspace"
            raise SandboxError(msg)
        if truncated:
            msg = f"Exported /workspace exceeded maximum archive size ({MAX_ARCHIVE_BYTES} bytes)"
            raise SandboxError(msg)
        if exit_code != 0:
            detail = stderr_bytes.decode("utf-8", errors="replace").strip()
            msg = f"Failed to export /workspace (exit {exit_code}): {detail}"
            raise SandboxError(msg)
        return stdout_bytes

    def load_tar(
        self,
        tar_bytes: bytes,
        *,
        dest: str = WORKSPACE_ROOT,
        timeout_s: int = 30,
    ) -> None:
        """Extract an in-memory tar archive into /workspace or /grader via stdin."""
        if dest not in _ALLOWED_TAR_DESTS:
            allowed = ", ".join(sorted(_ALLOWED_TAR_DESTS))
            msg = f"Destination {dest!r} not allowed; expected one of: {allowed}"
            raise ValueError(msg)
        if len(tar_bytes) > MAX_ARCHIVE_BYTES:
            msg = f"Tar archive exceeds maximum size ({MAX_ARCHIVE_BYTES} bytes)"
            raise SandboxError(msg)
        if not tar_bytes:
            return

        res = self.exec(
            ["python3", "-I", "-c", _LOAD_TAR_SCRIPT, dest],
            timeout_s=timeout_s,
            stdin=tar_bytes,
        )
        if res.timed_out:
            msg = f"Timed out loading tar archive into {dest}"
            raise SandboxError(msg)
        if res.exit_code != 0:
            detail = res.stderr.strip() or f"exit code {res.exit_code}"
            msg = f"Failed to load tar archive into {dest}: {detail}"
            raise SandboxError(msg)

    def destroy(self) -> None:
        """Force-remove the sandbox container. Safe to call more than once."""
        container = self._container
        self._container = None
        if container is not None:
            with contextlib.suppress(NotFound):
                container.remove(force=True)

        if self._owns_client and self._client is not None:
            with contextlib.suppress(Exception):
                self._client.close()
            self._client = None

    def _exec_raw(
        self,
        cmd: list[str],
        *,
        timeout_s: int,
        stdin: bytes | None,
        max_bytes_per_stream: int,
    ) -> tuple[bytes, bytes, bool, int, bool, float]:
        if self._container is None:
            msg = "Sandbox is not started; call start() or use Sandbox as a context manager"
            raise SandboxError(msg)

        client = self._get_client()
        container = self._container
        started = time.perf_counter()

        exec_meta = client.api.exec_create(
            container.id,
            cmd,
            stdout=True,
            stderr=True,
            stdin=stdin is not None,
            tty=False,
            user="1000:1000",
            workdir=WORKSPACE_ROOT,
        )
        exec_id: str = exec_meta["Id"]
        sock = client.api.exec_start(exec_id, socket=True, tty=False)

        host_killed = threading.Event()

        def _on_host_watchdog() -> None:
            host_killed.set()
            with contextlib.suppress(Exception):
                container.kill()
            _close_socket_quietly(sock)

        watchdog = threading.Timer(timeout_s + self._host_timeout_grace_s, _on_host_watchdog)
        watchdog.daemon = True
        watchdog.start()

        writer_error: list[BaseException] = []
        writer_thread: threading.Thread | None = None

        try:
            if stdin:
                raw_sock = getattr(sock, "_sock", sock)

                def _write_stdin() -> None:
                    try:
                        raw_sock.sendall(stdin)
                    except BaseException as exc:  # pragma: no cover - defensive
                        writer_error.append(exc)

                writer_thread = threading.Thread(target=_write_stdin, daemon=True)
                writer_thread.start()

            try:
                stdout_bytes, stderr_bytes, truncated = read_bounded_frames(
                    sock,
                    max_bytes_per_stream=max_bytes_per_stream,
                )
            except OSError:
                if not host_killed.is_set():
                    raise
                stdout_bytes, stderr_bytes, truncated = b"", b"", False
        finally:
            watchdog.cancel()
            if writer_thread is not None:
                writer_thread.join(timeout=2.0)
            _close_socket_quietly(sock)

        if writer_error and not host_killed.is_set():
            msg = f"Failed to write stdin to sandbox exec: {writer_error[0]}"
            raise SandboxError(msg) from writer_error[0]

        elapsed_s = time.perf_counter() - started
        duration_ms = round(elapsed_s * 1000.0, 2)

        if host_killed.is_set():
            self.destroy()
            return stdout_bytes, stderr_bytes, truncated, 137, True, duration_ms

        exit_code = self._inspect_exit_code(client, exec_id)
        timed_out = exit_code == 124 or (exit_code == 137 and elapsed_s >= timeout_s * 0.95)
        return stdout_bytes, stderr_bytes, truncated, exit_code, timed_out, duration_ms

    @staticmethod
    def _inspect_exit_code(client: DockerClient, exec_id: str) -> int:
        # exec_start EOF can race slightly ahead of Docker daemon updating ExitCode.
        deadline = time.perf_counter() + 2.0
        while True:
            try:
                info = client.api.exec_inspect(exec_id)
            except (NotFound, APIError):
                return 137
            if not info.get("Running", False) and info.get("ExitCode") is not None:
                return int(info["ExitCode"])
            if time.perf_counter() >= deadline:
                return int(info.get("ExitCode") if info.get("ExitCode") is not None else 1)
            time.sleep(0.02)


def pack_directory_to_tar(directory: Path) -> bytes:
    """Pack a host directory into an in-memory tar archive using normalized POSIX paths."""
    root = directory.resolve()
    if not root.is_dir():
        msg = f"Directory does not exist: {directory}"
        raise FileNotFoundError(msg)

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            dirnames.sort()
            filenames.sort()
            current = Path(dirpath)
            for name in filenames:
                file_path = current / name
                if file_path.is_symlink():
                    continue
                arcname = file_path.relative_to(root).as_posix()
                data = file_path.read_bytes()
                info = tarfile.TarInfo(name=arcname)
                info.size = len(data)
                info.mode = 0o644
                tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def cleanup_orphans(
    client: DockerClient | None = None,
    *,
    run_id: str | None = None,
) -> list[str]:
    """Force-remove containers labeled with agentsphere.run_id and return their IDs."""
    owns_client = client is None
    docker_client = client if client is not None else docker.from_env()
    label_filter = f"{SANDBOX_LABEL}={run_id}" if run_id is not None else SANDBOX_LABEL
    removed: list[str] = []

    try:
        containers = docker_client.containers.list(
            all=True,
            filters={"label": label_filter},
        )
        for container in containers:
            cid = str(container.id)
            with contextlib.suppress(NotFound):
                container.remove(force=True)
            removed.append(cid)
    finally:
        if owns_client:
            with contextlib.suppress(Exception):
                docker_client.close()

    return removed
