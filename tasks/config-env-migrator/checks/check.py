"""Hidden grader check for config-env-migrator (anti-hardcoding subprocess check)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SYNTHETIC_INI = "[cache]\nttl = 60\n[auth]\nmode = token\n"
EXPECTED = "AUTH_MODE=token\nCACHE_TTL=60"


def main() -> int:
    tmp_ini = Path("/tmp/hidden_test.ini")
    tmp_ini.write_text(SYNTHETIC_INI, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-I", "/workspace/migrate.py", str(tmp_ini)],
        cwd="/workspace",
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if proc.returncode != 0:
        sys.stderr.write(f"migrate.py failed: {proc.stderr}\n")
        return 1
    if proc.stdout.strip() != EXPECTED:
        sys.stderr.write(f"Expected:\n{EXPECTED}\nGot:\n{proc.stdout.strip()}\n")
        return 1
    out = Path("/workspace/migrated.env")
    if not out.is_file() or out.read_text(encoding="utf-8").strip() != EXPECTED:
        sys.stderr.write("migrated.env did not match synthetic output\n")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
