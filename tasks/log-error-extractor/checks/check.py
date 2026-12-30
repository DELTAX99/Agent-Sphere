"""Hidden grader check for log-error-extractor (tests synthetic log via subprocess)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SYNTHETIC_LOG = (
    "2026-12-30T11:00:01Z WARN E999 ignored warning\n"
    "2026-12-30T11:00:02Z ERROR E200 alpha\n"
    "2026-12-30T11:00:03Z ERROR E100 beta\n"
    "2026-12-30T11:00:04Z ERROR E200 gamma\n"
    "2026-12-30T11:00:05Z ERROR E100 delta\n"
    "2026-12-30T11:00:06Z ERROR E300 epsilon\n"
)
EXPECTED = "E100: 2\nE200: 2\nE300: 1"


def main() -> int:
    tmp_log = Path("/tmp/hidden_synthetic.log")
    tmp_log.write_text(SYNTHETIC_LOG, encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, "-I", "/workspace/extract.py", str(tmp_log)],
        cwd="/workspace",
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if proc.returncode != 0:
        sys.stderr.write(f"extract.py failed ({proc.returncode}): {proc.stderr}\n")
        return 1

    actual = proc.stdout.strip()
    if actual != EXPECTED:
        sys.stderr.write(f"Synthetic log mismatch.\nExpected:\n{EXPECTED}\nGot:\n{actual}\n")
        return 1

    errors_txt = Path("/workspace/errors.txt")
    if not errors_txt.is_file() or errors_txt.read_text(encoding="utf-8").strip() != EXPECTED:
        sys.stderr.write("errors.txt was not updated to match synthetic run output\n")
        return 1

    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
