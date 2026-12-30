"""Unit tests for Sandbox configuration, frame capping, watchdog, and cleanup (no Docker)."""

from __future__ import annotations

import struct
import threading
import time
from typing import Any

import pytest

from agentsphere.sandbox import (
    MAX_STREAM_BYTES,
    SANDBOX_LABEL,
    PathEscapeError,
    Sandbox,
    SandboxError,
    build_container_kwargs,
    cleanup_orphans,
    read_bounded_frames,
)


def _encode_docker_frame(stream_id: int, payload: bytes) -> bytes:
    return struct.pack(">BxxxL", stream_id, len(payload)) + payload


class _FakeSocket:
    """In-memory socket returning pre-framed Docker stream bytes."""

    def __init__(self, data: bytes) -> None:
        self._data = memoryview(data)
        self._pos = 0
        self.closed = False
        self.sent = bytearray()

    def recv(self, n: int) -> bytes:
        if self.closed or self._pos >= len(self._data):
            return b""
        chunk = bytes(self._data[self._pos : self._pos + n])
        self._pos += len(chunk)
        return chunk

    def sendall(self, data: bytes) -> None:
        self.sent.extend(data)

    def close(self) -> None:
        self.closed = True


class _HangingSocket:
    """Socket that blocks in recv() until closed by the host watchdog."""

    def __init__(self) -> None:
        self._closed = threading.Event()

    def recv(self, _n: int) -> bytes:
        self._closed.wait(timeout=5.0)
        raise OSError("socket closed by watchdog")

    def close(self) -> None:
        self._closed.set()


class _FakeContainer:
    def __init__(self, cid: str = "fake-cid") -> None:
        self.id = cid
        self.image = type("Img", (), {"id": "sha256:abc", "attrs": {"RepoDigests": []}})()
        self.remove_calls = 0
        self.kill_calls = 0

    def remove(self, *, force: bool = False) -> None:
        assert force is True
        self.remove_calls += 1

    def kill(self) -> None:
        self.kill_calls += 1


class _FakeAPI:
    def __init__(self, sock: Any, exit_code: int = 0) -> None:
        self._sock = sock
        self._exit_code = exit_code
        self.last_cmd: list[str] | None = None

    def exec_create(self, _cid: str, cmd: list[str], **_kwargs: Any) -> dict[str, str]:
        self.last_cmd = cmd
        return {"Id": "exec-1"}

    def exec_start(self, _exec_id: str, **_kwargs: Any) -> Any:
        return self._sock

    def exec_inspect(self, _exec_id: str) -> dict[str, Any]:
        return {"Running": False, "ExitCode": self._exit_code}


class _FakeContainers:
    def __init__(self, container: _FakeContainer) -> None:
        self._container = container
        self.last_run_kwargs: dict[str, Any] | None = None
        self.list_filters: dict[str, Any] | None = None

    def run(self, **kwargs: Any) -> _FakeContainer:
        self.last_run_kwargs = kwargs
        return self._container

    def list(self, *, all: bool = False, filters: dict[str, Any] | None = None) -> list[Any]:
        assert all is True
        self.list_filters = filters
        return [self._container]


class _FakeClient:
    def __init__(self, container: _FakeContainer, sock: Any, exit_code: int = 0) -> None:
        self.containers = _FakeContainers(container)
        self.api = _FakeAPI(sock, exit_code=exit_code)
        self.closed = False

    def close(self) -> None:
        self.closed = True


def test_build_container_kwargs_matches_security_spec() -> None:
    kwargs = build_container_kwargs(
        image="agentsphere-sandbox:py312",
        run_id="run-123",
        runtime="runsc",
    )

    assert kwargs["image"] == "agentsphere-sandbox:py312"
    assert kwargs["command"] == ["sleep", "infinity"]
    assert kwargs["detach"] is True
    assert kwargs["init"] is True
    assert kwargs["user"] == "1000:1000"
    assert kwargs["network_mode"] == "none"
    assert kwargs["read_only"] is True
    assert kwargs["cap_drop"] == ["ALL"]
    assert kwargs["security_opt"] == ["no-new-privileges"]
    assert kwargs["pids_limit"] == 128
    assert kwargs["mem_limit"] == "512m"
    assert kwargs["memswap_limit"] == "512m"
    assert kwargs["nano_cpus"] == 1_000_000_000
    assert kwargs["tmpfs"] == {
        "/workspace": "rw,size=64m,uid=1000,gid=1000",
        "/tmp": "rw,size=64m",
        "/grader": "rw,size=16m,uid=1000,gid=1000",
    }
    assert kwargs["labels"] == {SANDBOX_LABEL: "run-123"}
    assert kwargs["runtime"] == "runsc"
    assert "privileged" not in kwargs
    assert "volumes" not in kwargs
    assert "environment" not in kwargs


def test_read_bounded_frames_caps_each_stream_independently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Patch docker.utils.socket.read so FakeSocket works without a real OS fd.
    def _fake_read(sock: Any, n: int = 4096) -> bytes:
        result: bytes = sock.recv(n)
        return result

    monkeypatch.setattr("docker.utils.socket.read", _fake_read)

    stream = _encode_docker_frame(1, b"A" * (MAX_STREAM_BYTES + 500)) + _encode_docker_frame(
        2, b"B" * (MAX_STREAM_BYTES + 100)
    )
    stdout, stderr, truncated = read_bounded_frames(_FakeSocket(stream))

    assert len(stdout) == MAX_STREAM_BYTES
    assert len(stderr) == MAX_STREAM_BYTES
    assert stdout == b"A" * MAX_STREAM_BYTES
    assert stderr == b"B" * MAX_STREAM_BYTES
    assert truncated is True


def test_sandbox_destroy_is_idempotent_and_exec_requires_start() -> None:
    container = _FakeContainer()
    client = _FakeClient(container, _FakeSocket(b""))
    sandbox = Sandbox(client=client)

    with pytest.raises(SandboxError, match="not started"):
        sandbox.exec(["echo", "hi"], timeout_s=5)

    sandbox.start()
    assert sandbox.container_id == "fake-cid"
    assert sandbox.image_digest == "sha256:abc"

    sandbox.destroy()
    sandbox.destroy()  # safe to call twice
    assert container.remove_calls == 1


def test_host_watchdog_kills_container_when_exec_hangs(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_read(sock: Any, n: int = 4096) -> bytes:
        result: bytes = sock.recv(n)
        return result

    monkeypatch.setattr("docker.utils.socket.read", _fake_read)

    container = _FakeContainer()
    client = _FakeClient(container, _HangingSocket())
    sandbox = Sandbox(client=client, host_timeout_grace_s=0.1)
    sandbox.start()

    started = time.perf_counter()
    res = sandbox.exec(["sleep", "999"], timeout_s=1)
    elapsed = time.perf_counter() - started

    assert res.timed_out is True
    assert res.exit_code == 137
    assert container.kill_calls == 1
    assert container.remove_calls == 1
    assert elapsed < 3.0


def test_resolve_workspace_path_rejects_null_bytes_before_exec() -> None:
    container = _FakeContainer()
    client = _FakeClient(container, _FakeSocket(b""))
    sandbox = Sandbox(client=client)
    sandbox.start()

    with pytest.raises(PathEscapeError):
        sandbox.resolve_workspace_path("/workspace/foo\x00bar")


def test_cleanup_orphans_filters_by_label_and_removes() -> None:
    container = _FakeContainer("orphan-1")
    client = _FakeClient(container, _FakeSocket(b""))

    removed = cleanup_orphans(client=client, run_id="run-999")

    assert removed == ["orphan-1"]
    assert container.remove_calls == 1
    assert client.containers.list_filters == {"label": f"{SANDBOX_LABEL}=run-999"}
