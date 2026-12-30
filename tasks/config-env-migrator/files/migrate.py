"""Starter script for migrating INI settings to sorted uppercase .env format."""

from __future__ import annotations

import sys


def main() -> int:
    if len(sys.argv) < 2:
        return 1
    # TODO: parse INI with configparser, emit sorted SECTION_KEY=VALUE lines
    # to stdout and /workspace/migrated.env
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
