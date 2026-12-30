"""Hidden grader check for jsonl-session-stats."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

EXPECTED = {
    "u1": {"sessions": 2, "total_duration_ms": 6000, "error_rate": 0.3333},
    "u2": {"sessions": 1, "total_duration_ms": 1000, "error_rate": 0.0},
    "u3": {"sessions": 2, "total_duration_ms": 1000, "error_rate": 1.0},
}


def main() -> int:
    path = Path("/workspace/stats.json")
    if not path.is_file():
        sys.stderr.write("Missing /workspace/stats.json\n")
        return 1
    actual = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(actual, dict) or set(actual.keys()) != set(EXPECTED.keys()):
        sys.stderr.write(f"Unexpected keys: {actual!r}\n")
        return 1
    for uid, exp in EXPECTED.items():
        got = actual[uid]
        if (
            got.get("sessions") != exp["sessions"]
            or got.get("total_duration_ms") != exp["total_duration_ms"]
            or not math.isclose(
                float(got.get("error_rate", -1)), float(exp["error_rate"]), abs_tol=1e-4
            )
        ):
            sys.stderr.write(f"Mismatch for {uid}: expected {exp}, got {got}\n")
            return 1
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
