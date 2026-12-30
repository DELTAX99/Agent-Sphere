"""Starter script (incomplete) for extracting error counts from a log file."""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) < 2:
        return 1
    _ = Path(sys.argv[1]).read_text(encoding="utf-8")
    # TODO: count ERROR codes, print CODE: COUNT lines, and write /workspace/errors.txt
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
