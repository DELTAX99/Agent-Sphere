"""Grader check implementations executed inside a fresh isolated container."""

from __future__ import annotations

from typing import Protocol

from agentsphere.models import (
    CheckResult,
    CheckSpec,
    CommandCheck,
    ExecResult,
    FileContainsCheck,
    FileExistsCheck,
    OutputEqualsCheck,
)
from agentsphere.sandbox import PathEscapeError, SandboxError

_FILE_EXISTS_SCRIPT = (
    "import os, sys\n"
    "p = sys.argv[1]\n"
    "if os.path.exists(p):\n"
    "    sys.exit(0)\n"
    "sys.stderr.write(f'Path does not exist: {p}')\n"
    "sys.exit(1)\n"
)

_FILE_CONTAINS_SCRIPT = (
    "import os, sys\n"
    "p = sys.argv[1]\n"
    "needle = sys.stdin.buffer.read().decode('utf-8')\n"
    "if not os.path.isfile(p):\n"
    "    sys.stderr.write(f'Not a regular file: {p}')\n"
    "    sys.exit(2)\n"
    "with open(p, 'r', encoding='utf-8', errors='replace') as f:\n"
    "    content = f.read()\n"
    "if needle in content:\n"
    "    sys.exit(0)\n"
    "sys.stderr.write(f'Expected substring not found in {p}')\n"
    "sys.exit(1)\n"
)


class CheckSandbox(Protocol):
    """Minimal sandbox interface needed to evaluate checks."""

    def exec(
        self,
        argv: list[str],
        timeout_s: int,
        stdin: bytes | None = None,
    ) -> ExecResult: ...

    def resolve_workspace_path(self, path: str, *, timeout_s: int = 5) -> str: ...


def _combine_output(res: ExecResult) -> str:
    parts: list[str] = []
    if res.stdout:
        parts.append(res.stdout)
    if res.stderr:
        parts.append(res.stderr)
    if res.timed_out:
        parts.append("[timed out]")
    if res.truncated:
        parts.append("[truncated]")
    return "\n".join(p.rstrip("\n") for p in parts if p)


def run_check(
    sandbox: CheckSandbox,
    check: CheckSpec,
    *,
    run_id: str,
    check_index: int,
    timeout_s: int = 30,
) -> CheckResult:
    """Execute one CheckSpec inside the grader container and return a CheckResult."""
    if isinstance(check, CommandCheck):
        res = sandbox.exec(["sh", "-c", check.run], timeout_s=timeout_s)
        passed = (not res.timed_out) and (res.exit_code == check.expect_exit)
        return CheckResult(
            run_id=run_id,
            check_index=check_index,
            passed=passed,
            exit_code=res.exit_code,
            output=_combine_output(res),
        )

    if isinstance(check, FileExistsCheck):
        try:
            resolved = sandbox.resolve_workspace_path(check.path, timeout_s=min(timeout_s, 10))
        except (PathEscapeError, SandboxError) as exc:
            return CheckResult(
                run_id=run_id,
                check_index=check_index,
                passed=False,
                exit_code=None,
                output=str(exc),
            )
        res = sandbox.exec(
            ["python3", "-I", "-c", _FILE_EXISTS_SCRIPT, resolved],
            timeout_s=min(timeout_s, 10),
        )
        passed = (not res.timed_out) and (res.exit_code == 0)
        return CheckResult(
            run_id=run_id,
            check_index=check_index,
            passed=passed,
            exit_code=res.exit_code,
            output=_combine_output(res) or (f"exists: {resolved}" if passed else ""),
        )

    if isinstance(check, FileContainsCheck):
        try:
            resolved = sandbox.resolve_workspace_path(check.path, timeout_s=min(timeout_s, 10))
        except (PathEscapeError, SandboxError) as exc:
            return CheckResult(
                run_id=run_id,
                check_index=check_index,
                passed=False,
                exit_code=None,
                output=str(exc),
            )
        res = sandbox.exec(
            ["python3", "-I", "-c", _FILE_CONTAINS_SCRIPT, resolved],
            timeout_s=min(timeout_s, 10),
            stdin=check.text.encode("utf-8"),
        )
        passed = (not res.timed_out) and (res.exit_code == 0)
        return CheckResult(
            run_id=run_id,
            check_index=check_index,
            passed=passed,
            exit_code=res.exit_code,
            output=_combine_output(res) or (f"contains text in {resolved}" if passed else ""),
        )

    if isinstance(check, OutputEqualsCheck):
        res = sandbox.exec(["sh", "-c", check.run], timeout_s=timeout_s)
        actual = res.stdout.strip() if check.strip else res.stdout
        expected = check.expected.strip() if check.strip else check.expected
        passed = (
            (not res.timed_out)
            and (not res.truncated)
            and (res.exit_code == check.expect_exit)
            and (actual == expected)
        )
        output = _combine_output(res)
        if not passed and res.exit_code == check.expect_exit and not res.timed_out:
            output = f"Output mismatch.\nExpected:\n{expected}\nGot:\n{actual}"
        return CheckResult(
            run_id=run_id,
            check_index=check_index,
            passed=passed,
            exit_code=res.exit_code,
            output=output,
        )

    msg = f"Unsupported check type: {type(check)!r}"
    raise TypeError(msg)
