"""Starter script for finding duplicate files by SHA-256 hash."""

from __future__ import annotations

import sys


def main() -> int:
    if len(sys.argv) < 3:
        return 1
    # TODO: walk sys.argv[1], hash files with hashlib.sha256, write sorted duplicate
    # groups (relative POSIX paths) as JSON to sys.argv[2]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
