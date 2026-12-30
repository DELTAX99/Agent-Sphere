"""Hidden grader check for fix-semver-sort (subprocess isolated)."""

from __future__ import annotations

import json
import subprocess
import sys

HARNESS = """\
import json, sys
sys.path.insert(0, "/workspace")
from semver import sort_versions

inp = [
    "2.0.0",
    "1.10.0",
    "1.2.0",
    "1.2.0-beta.2",
    "1.2.0-beta.11",
    "1.2.0-alpha",
    "1.2.0-alpha.1",
    "0.9.9",
]
print(json.dumps(sort_versions(inp)))
"""

EXPECTED = [
    "0.9.9",
    "1.2.0-alpha",
    "1.2.0-alpha.1",
    "1.2.0-beta.2",
    "1.2.0-beta.11",
    "1.2.0",
    "1.10.0",
    "2.0.0",
]


def main() -> int:
    proc = subprocess.run(
        [sys.executable, "-I", "-c", HARNESS],
        cwd="/workspace",
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if proc.returncode != 0:
        sys.stderr.write(f"Subprocess failed: {proc.stderr}\n")
        return 1
    actual = json.loads(proc.stdout.strip())
    if actual != EXPECTED:
        sys.stderr.write(f"Expected {EXPECTED}, got {actual}\n")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
