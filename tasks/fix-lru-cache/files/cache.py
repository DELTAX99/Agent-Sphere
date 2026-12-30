"""In-memory Least Recently Used (LRU) cache."""

from __future__ import annotations

from collections import OrderedDict


class LRUCache:
    """Fixed-capacity LRU cache."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.capacity = capacity
        self._data: OrderedDict[str, int] = OrderedDict()

    def get(self, key: str) -> int | None:
        if key not in self._data:
            return None
        return self._data[key]

    def put(self, key: str, value: int) -> None:
        self._data[key] = value
        if len(self._data) > self.capacity:
            self._data.popitem(last=True)
