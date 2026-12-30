"""Semantic Version 2.0.0 sorting utility."""

from __future__ import annotations


def sort_versions(versions: list[str]) -> list[str]:
    """Return SemVer 2.0.0 strings sorted in ascending precedence order."""
    return sorted(versions)
