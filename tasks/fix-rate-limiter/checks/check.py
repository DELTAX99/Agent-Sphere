"""Hidden grader check for fix-rate-limiter (subprocess isolated)."""

from __future__ import annotations

import json
import subprocess
import sys

HARNESS = """\
import json, sys
sys.path.insert(0, "/workspace")
from limiter import SlidingWindowLimiter

lim = SlidingWindowLimiter(max_requests=2, window_seconds=10.0)
seq = [
    lim.allow(0.0),
    lim.allow(2.0),
    lim.allow(3.0),
    lim.allow(4.0),
    lim.allow(10.0),
    lim.allow(11.0),
    lim.allow(12.0),
]

bad = False
try:
    SlidingWindowLimiter(0, 5.0)
except ValueError:
    bad = True

print(json.dumps({"seq": seq, "bad": bad}, sort_keys=True))
"""

EXPECTED = {
    "bad": True,
    "seq": [True, True, False, False, True, False, True],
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
