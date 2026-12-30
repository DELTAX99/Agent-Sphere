"""Hidden grader check for json-dedupe-merge."""

from __future__ import annotations

import json
import sys
from pathlib import Path

EXPECTED = [
    {"email": "alice@example.com", "name": "Alice New", "updated_at": "2026-03-01T08:30:00Z"},
    {"email": "bob@example.com", "name": "Bob Latest", "updated_at": "2026-02-05T12:00:00Z"},
    {"email": "carol@example.com", "name": "Carol", "updated_at": "2026-02-20T09:00:00Z"},
]


def main() -> int:
    path = Path("/workspace/merged_users.json")
    if not path.is_file():
        sys.stderr.write("Missing /workspace/merged_users.json\n")
        return 1
    actual = json.loads(path.read_text(encoding="utf-8"))
    if actual != EXPECTED:
        sys.stderr.write(f"Expected:\n{EXPECTED}\nGot:\n{actual}\n")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
