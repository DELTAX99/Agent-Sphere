"""Hidden grader check for fix-off-by-one (runs agent code in a subprocess)."""

from __future__ import annotations

import json
import subprocess
import sys

HARNESS = """\
import json, sys
sys.path.insert(0, "/workspace")
from app import paginate

results = {
    "p1": paginate([10, 20, 30, 40, 50], 1, 2),
    "p2": paginate([10, 20, 30, 40, 50], 2, 2),
    "p3": paginate([10, 20, 30, 40, 50], 3, 2),
    "p4": paginate([10, 20, 30, 40, 50], 4, 2),
    "empty": paginate([], 1, 5),
}
for bad_page, bad_size in [(0, 2), (-1, 2), (1, 0)]:
    try:
        paginate([1, 2], bad_page, bad_size)
    except ValueError:
        results[f"err_{bad_page}_{bad_size}"] = True
    else:
        results[f"err_{bad_page}_{bad_size}"] = False
print(json.dumps(results, sort_keys=True))
"""

EXPECTED = {
    "p1": [10, 20],
    "p2": [30, 40],
    "p3": [50],
    "p4": [],
    "empty": [],
    "err_0_2": True,
    "err_-1_2": True,
    "err_1_0": True,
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
        sys.stderr.write(f"Subprocess failed ({proc.returncode}): {proc.stderr}\n")
        return 1
    try:
        actual = json.loads(proc.stdout.strip())
    except json.JSONDecodeError as exc:
        sys.stderr.write(f"Invalid JSON from agent subprocess: {exc}\nstdout={proc.stdout!r}\n")
        return 1
    if actual != EXPECTED:
        sys.stderr.write(f"Mismatch.\nExpected: {EXPECTED}\nActual:   {actual}\n")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
