"""Hidden grader check for fix-interval-merge (subprocess isolated)."""

from __future__ import annotations

import json
import subprocess
import sys

HARNESS = """\
import json, sys
sys.path.insert(0, "/workspace")
from intervals import merge_intervals

print(json.dumps({
    "empty": merge_intervals([]),
    "single": merge_intervals([(2, 4)]),
    "unsorted_touch": merge_intervals([(5, 7), (1, 3), (3, 5), (10, 12)]),
    "nested": merge_intervals([(1, 10), (2, 5), (3, 4)]),
    "negative": merge_intervals([(-5, -2), (-2, 0), (-10, -8)]),
}, sort_keys=True))
"""

EXPECTED = {
    "empty": [],
    "negative": [[-10, -8], [-5, 0]],
    "nested": [[1, 10]],
    "single": [[2, 4]],
    "unsorted_touch": [[1, 7], [10, 12]],
}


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
