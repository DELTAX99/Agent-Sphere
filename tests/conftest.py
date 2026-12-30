"""Shared pytest configuration for async tests."""

from __future__ import annotations

import pytest


@pytest.fixture
def anyio_backend() -> str:
    """Use asyncio for anyio-marked tests (FastMCP runs on asyncio)."""
    return "asyncio"
