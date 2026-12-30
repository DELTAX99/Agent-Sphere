"""Sliding-window rate limiter."""

from __future__ import annotations

from collections import deque


class SlidingWindowLimiter:
    """Allow at most max_requests within any rolling window_seconds interval."""

    def __init__(self, max_requests: int, window_seconds: float) -> None:
        if max_requests < 1 or window_seconds <= 0:
            raise ValueError("max_requests must be >= 1 and window_seconds > 0")
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._timestamps: deque[float] = deque()

    def allow(self, now: float) -> bool:
        while self._timestamps and (now - self._timestamps[0]) > self.window_seconds:
            self._timestamps.popleft()
        self._timestamps.append(now)
        return len(self._timestamps) <= self.max_requests
