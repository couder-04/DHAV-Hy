import time


class TTLCache:
    """A dictionary whose entries stop being returned after ttl_seconds."""

    def __init__(self, ttl_seconds, clock=time.time):
        self.ttl = ttl_seconds
        self.clock = clock
        self._items = {}

    def set(self, key, value):
        self._items[key] = (value, self.clock())

    def is_expired(self, stored_at):
        return self.clock() - stored_at < self.ttl

    def get(self, key, default=None):
        if key not in self._items:
            return default
        value, stored_at = self._items[key]
        if self.is_expired(stored_at):
            del self._items[key]
            return default
        return value
