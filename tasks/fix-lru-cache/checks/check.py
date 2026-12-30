"""Hidden grader check for fix-lru-cache (subprocess isolated)."""

from __future__ import annotations

import json
import subprocess
import sys

HARNESS = """\
import json, sys
sys.path.insert(0, "/workspace")
from cache import LRUCache

c = LRUCache(2)
c.put("a", 1)
c.put("b", 2)
v_a1 = c.get("a")
c.put("c", 3)
v_b = c.get("b")
c.put("a", 10)
c.put("d", 4)
v_c = c.get("c")
v_a2 = c.get("a")
v_d = c.get("d")

c1 = LRUCache(1)
c1.put("x", 9)
c1.put("y", 8)

bad_cap = False
try:
    LRUCache(0)
except ValueError:
    bad_cap = True

print(json.dumps({
    "v_a1": v_a1,
    "v_b": v_b,
    "v_c": v_c,
    "v_a2": v_a2,
    "v_d": v_d,
    "c1_x": c1.get("x"),
    "c1_y": c1.get("y"),
    "bad_cap": bad_cap,
}, sort_keys=True))
"""

EXPECTED = {
    "bad_cap": True,
    "c1_x": None,
    "c1_y": 8,
    "v_a1": 1,
    "v_a2": 10,
    "v_b": None,
    "v_c": None,
    "v_d": 4,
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
