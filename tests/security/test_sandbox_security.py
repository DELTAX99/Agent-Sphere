"""Live Docker security tests proving every sandbox isolation control holds."""

from __future__ import annotations

import io
import tarfile
import time
import uuid

import docker
import pytest

from agentsphere.sandbox import (
    MAX_STREAM_BYTES,
    SANDBOX_LABEL,
    PathEscapeError,
    Sandbox,
    cleanup_orphans,
)

SANDBOX_IMAGE = "agentsphere-sandbox:py312"


def _list_labeled_containers(run_id: str | None = None) -> list[str]:
    client = docker.from_env()
    try:
        label_filter = f"{SANDBOX_LABEL}={run_id}" if run_id is not None else SANDBOX_LABEL
        containers = client.containers.list(all=True, filters={"label": label_filter})
        return [str(c.id) for c in containers]
    finally:
        client.close()


def test_network_access_blocked() -> None:
    run_id = f"sec-net-{uuid.uuid4().hex[:8]}"
    script = (
        "import socket, sys\n"
        "s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
        "s.settimeout(2)\n"
        "try:\n"
        "    s.connect(('1.1.1.1', 53))\n"
        "except OSError as exc:\n"
        "    print(f'NET_BLOCKED:{exc}')\n"
        "    sys.exit(1)\n"
        "sys.exit(0)\n"
    )
    with Sandbox(SANDBOX_IMAGE, run_id=run_id) as sb:
        res = sb.exec(["python3", "-I", "-c", script], timeout_s=5)
        assert res.exit_code != 0
        assert "NET_BLOCKED:" in res.stdout

    assert _list_labeled_containers(run_id) == []


def test_writing_outside_allowed_mounts_fails() -> None:
    run_id = f"sec-ro-{uuid.uuid4().hex[:8]}"
    with Sandbox(SANDBOX_IMAGE, run_id=run_id) as sb:
        for forbidden_path in ("/etc/agentsphere_test", "/var/agentsphere_test", "/pwn.txt"):
            res = sb.exec(
                [
                    "python3",
                    "-I",
                    "-c",
                    f"open({forbidden_path!r}, 'w').write('nope')",
                ],
                timeout_s=5,
            )
            assert res.exit_code != 0
            assert "Read-only file system" in res.stderr or "Permission denied" in res.stderr

        # Writing inside allowed tmpfs mounts works as non-root uid 1000.
        ok = sb.exec(
            ["sh", "-c", "echo ok > /workspace/ok.txt && echo ok > /tmp/ok.txt && id -u"],
            timeout_s=5,
        )
        assert ok.exit_code == 0
        assert ok.stdout.strip() == "1000"

    assert _list_labeled_containers(run_id) == []


def test_fork_bomb_contained() -> None:
    run_id = f"sec-fork-{uuid.uuid4().hex[:8]}"
    script = (
        "import os, time\n"
        "pids = []\n"
        "try:\n"
        "    for _ in range(300):\n"
        "        pid = os.fork()\n"
        "        if pid == 0:\n"
        "            time.sleep(3)\n"
        "            os._exit(0)\n"
        "        pids.append(pid)\n"
        "except OSError as exc:\n"
        "    print(f'FORK_BLOCKED:{exc.errno}:{len(pids)}')\n"
        "    raise SystemExit(42)\n"
        "raise SystemExit(0)\n"
    )
    with Sandbox(SANDBOX_IMAGE, run_id=run_id) as sb:
        res = sb.exec(["python3", "-I", "-c", script], timeout_s=10)
        assert res.exit_code == 42
        assert "FORK_BLOCKED:" in res.stdout
        forked_count = int(res.stdout.strip().split(":")[-1])
        assert forked_count < 128

    assert _list_labeled_containers(run_id) == []


def test_excess_memory_contained() -> None:
    run_id = f"sec-mem-{uuid.uuid4().hex[:8]}"
    # Allocate and touch pages across 650 MB to trigger the 512m cgroup limit.
    script = (
        "buf = bytearray(650 * 1024 * 1024)\nfor i in range(0, len(buf), 4096):\n    buf[i] = 1\n"
    )
    with Sandbox(SANDBOX_IMAGE, run_id=run_id) as sb:
        res = sb.exec(["python3", "-I", "-c", script], timeout_s=15)
        assert res.exit_code != 0
        assert res.exit_code == 137 or "MemoryError" in res.stderr
        assert res.timed_out is False

    assert _list_labeled_containers(run_id) == []


def test_command_that_never_ends_is_terminated() -> None:
    run_id = f"sec-timeout-{uuid.uuid4().hex[:8]}"
    with Sandbox(SANDBOX_IMAGE, run_id=run_id) as sb:
        # 1. Normal infinite command stopped by GNU timeout (exit 124).
        started = time.perf_counter()
        res1 = sb.exec(["sleep", "60"], timeout_s=2)
        elapsed1 = time.perf_counter() - started
        assert res1.timed_out is True
        assert res1.exit_code == 124
        assert elapsed1 < 8.0

        # 2. Process ignoring SIGTERM still stopped by timeout -k 2 (SIGKILL).
        ignore_term = (
            "import signal, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\ntime.sleep(60)\n"
        )
        started2 = time.perf_counter()
        res2 = sb.exec(["python3", "-I", "-c", ignore_term], timeout_s=1)
        elapsed2 = time.perf_counter() - started2
        assert res2.timed_out is True
        assert res2.exit_code == 137
        assert elapsed2 < 8.0

    assert _list_labeled_containers(run_id) == []


def test_huge_output_capped_at_16kb_per_stream() -> None:
    run_id = f"sec-out-{uuid.uuid4().hex[:8]}"
    script = "import sys\nsys.stdout.write('O' * 200000)\nsys.stderr.write('E' * 200000)\n"
    with Sandbox(SANDBOX_IMAGE, run_id=run_id) as sb:
        res = sb.exec(["python3", "-I", "-c", script], timeout_s=10)
        assert res.exit_code == 0
        assert res.truncated is True
        assert len(res.stdout.encode("utf-8")) == MAX_STREAM_BYTES
        assert len(res.stderr.encode("utf-8")) == MAX_STREAM_BYTES

    assert _list_labeled_containers(run_id) == []


def test_symlink_pointing_outside_workspace_rejected_and_not_exported() -> None:
    run_id = f"sec-sym-{uuid.uuid4().hex[:8]}"
    with Sandbox(SANDBOX_IMAGE, run_id=run_id) as sb:
        setup = sb.exec(
            [
                "sh",
                "-c",
                (
                    "echo safe-content > /workspace/safe.txt && "
                    "ln -s /etc/passwd /workspace/escape_file && "
                    "ln -s /etc /workspace/escape_dir"
                ),
            ],
            timeout_s=5,
        )
        assert setup.exit_code == 0

        assert sb.resolve_workspace_path("safe.txt") == "/workspace/safe.txt"
        assert sb.resolve_workspace_path("/workspace/safe.txt") == "/workspace/safe.txt"

        for bad_path in (
            "/workspace/escape_file",
            "escape_file",
            "/workspace/escape_dir/passwd",
            "escape_dir/passwd",
            "../etc/passwd",
            "/etc/passwd",
        ):
            with pytest.raises(PathEscapeError):
                sb.resolve_workspace_path(bad_path)

        archive_bytes = sb.export_workspace()
        with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:*") as tar:
            names = tar.getnames()
            assert "safe.txt" in names
            assert "escape_file" not in names
            assert "escape_dir" not in names
            extracted = tar.extractfile("safe.txt")
            assert extracted is not None
            assert extracted.read().strip() == b"safe-content"

        assert b"root:x:0:0:" not in archive_bytes

    assert _list_labeled_containers(run_id) == []


def test_stdin_write_into_tmpfs_workspace_and_export() -> None:
    run_id = f"sec-stdin-{uuid.uuid4().hex[:8]}"
    payload = b"hello from stdin\nline 2 with \x00 binary bytes\n"
    write_script = "import sys\nopen(sys.argv[1], 'wb').write(sys.stdin.buffer.read())\n"

    with Sandbox(SANDBOX_IMAGE, run_id=run_id) as sb:
        res = sb.exec(
            ["python3", "-I", "-c", write_script, "/workspace/data.bin"],
            timeout_s=10,
            stdin=payload,
        )
        assert res.exit_code == 0

        archive_bytes = sb.export_workspace()
        with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:*") as tar:
            member = tar.extractfile("data.bin")
            assert member is not None
            assert member.read() == payload

    assert _list_labeled_containers(run_id) == []


def test_orphan_cleanup_removes_abandoned_containers() -> None:
    run_id = f"sec-orphan-{uuid.uuid4().hex[:8]}"
    sb = Sandbox(SANDBOX_IMAGE, run_id=run_id)
    sb.start()
    cid = sb.container_id
    assert cid is not None
    assert cid in _list_labeled_containers(run_id)

    removed = cleanup_orphans(run_id=run_id)
    assert cid in removed
    assert _list_labeled_containers(run_id) == []

    # destroy() remains safe even after external orphan cleanup.
    sb.destroy()
    assert _list_labeled_containers() == []
