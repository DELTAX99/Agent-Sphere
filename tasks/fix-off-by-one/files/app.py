"""Simple pagination helper."""

from __future__ import annotations


def paginate(items: list[int], page: int, per_page: int) -> list[int]:
    """Return the 1-indexed page of items."""
    if page < 1 or per_page < 1:
        raise ValueError("page and per_page must be positive integers")
    start = page * per_page
    end = start + per_page
    return items[start:end]
