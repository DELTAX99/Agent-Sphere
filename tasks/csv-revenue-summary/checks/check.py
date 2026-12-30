"""Hidden grader check for csv-revenue-summary."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

EXPECTED_BY_REGION = {
    "east": 300.0,
    "north": 200.0,
    "south": 100.0,
}
EXPECTED_GRAND_TOTAL = 600.0


def main() -> int:
    summary_path = Path("/workspace/summary.json")
    if not summary_path.is_file():
        sys.stderr.write("Missing /workspace/summary.json\n")
        return 1

    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        sys.stderr.write(f"Invalid JSON in summary.json: {exc}\n")
        return 1

    if not isinstance(data, dict) or set(data.keys()) != {"by_region", "grand_total"}:
        sys.stderr.write(f"Unexpected top-level keys: {data!r}\n")
        return 1

    by_region = data["by_region"]
    if not isinstance(by_region, dict) or set(by_region.keys()) != set(EXPECTED_BY_REGION.keys()):
        sys.stderr.write(f"Unexpected regions: {by_region!r}\n")
        return 1

    for region, expected in EXPECTED_BY_REGION.items():
        val = by_region[region]
        if not isinstance(val, (int, float)) or not math.isclose(
            float(val), expected, abs_tol=1e-6
        ):
            sys.stderr.write(f"Region {region!r}: expected {expected}, got {val!r}\n")
            return 1

    grand = data["grand_total"]
    if not isinstance(grand, (int, float)) or not math.isclose(
        float(grand), EXPECTED_GRAND_TOTAL, abs_tol=1e-6
    ):
        sys.stderr.write(f"grand_total: expected {EXPECTED_GRAND_TOTAL}, got {grand!r}\n")
        return 1

    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
