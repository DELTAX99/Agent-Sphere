"""Hidden grader check for yaml-inventory-reconcile."""

from __future__ import annotations

import json
import sys
from pathlib import Path

EXPECTED = {
    "backordered": {"B200": 4, "D400": 2},
    "remaining": {"A100": 3, "B200": 0, "C300": 0, "D400": 0},
}


def main() -> int:
    path = Path("/workspace/reconciled.json")
    if not path.is_file():
        sys.stderr.write("Missing /workspace/reconciled.json\n")
        return 1
    actual = json.loads(path.read_text(encoding="utf-8"))
    if actual != EXPECTED:
        sys.stderr.write(f"Expected {EXPECTED}, got {actual}\n")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
