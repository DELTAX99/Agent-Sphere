"""Hidden grader check for csv-anomaly-detector."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

EXPECTED = [
    {"sensor_id": "s1", "timestamp": "2026-12-30T00:07:00Z", "value": 25.0},
    {"sensor_id": "s3", "timestamp": "2026-12-30T00:07:00Z", "value": 10.0},
]


def main() -> int:
    path = Path("/workspace/anomalies.json")
    if not path.is_file():
        sys.stderr.write("Missing /workspace/anomalies.json\n")
        return 1
    actual = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(actual, list) or len(actual) != len(EXPECTED):
        sys.stderr.write(f"Expected {EXPECTED}, got {actual}\n")
        return 1
    for exp, got in zip(EXPECTED, actual, strict=True):
        if (
            not isinstance(got, dict)
            or got.get("sensor_id") != exp["sensor_id"]
            or got.get("timestamp") != exp["timestamp"]
            or not math.isclose(float(got.get("value", -1)), float(exp["value"]), abs_tol=1e-6)
        ):
            sys.stderr.write(f"Mismatch: expected {exp}, got {got}\n")
            return 1
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
