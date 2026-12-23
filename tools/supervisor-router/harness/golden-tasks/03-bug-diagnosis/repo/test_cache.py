import unittest

from cache import TTLCache


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class TTLCacheTest(unittest.TestCase):
    def test_fresh_value_is_returned(self):
        clock = FakeClock()
        cache = TTLCache(60, clock)
        cache.set("a", 1)
        clock.now += 5
        self.assertEqual(cache.get("a"), 1)

    def test_old_value_expires(self):
        clock = FakeClock()
        cache = TTLCache(60, clock)
        cache.set("a", 1)
        clock.now += 61
        self.assertIsNone(cache.get("a"))


if __name__ == "__main__":
    unittest.main()
