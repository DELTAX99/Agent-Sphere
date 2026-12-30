"""Starter script for generating a Markdown table of contents."""

from __future__ import annotations

import sys


def main() -> int:
    if len(sys.argv) < 2:
        return 1
    # TODO: parse headings (# to ###) outside ``` fences and print nested bullets
    # indent = "  " * (level - 1); slug = lowercase alphanumeric words joined by "-"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
