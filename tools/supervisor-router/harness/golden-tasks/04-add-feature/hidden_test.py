import unittest

from inventory import Inventory


class RemoveTest(unittest.TestCase):
    def setUp(self):
        self.inv = Inventory()
        self.inv.add("bolt", 5)

    def test_remove_lowers_count(self):
        self.inv.remove("bolt", 2)
        self.assertEqual(self.inv.count("bolt"), 3)

    def test_remove_to_zero(self):
        self.inv.remove("bolt", 5)
        self.assertEqual(self.inv.count("bolt"), 0)

    def test_remove_too_many_raises_and_keeps_count(self):
        with self.assertRaises(ValueError):
            self.inv.remove("bolt", 6)
        self.assertEqual(self.inv.count("bolt"), 5)

    def test_remove_unknown_raises(self):
        with self.assertRaises(ValueError):
            self.inv.remove("nut", 1)

    def test_remove_non_positive_raises(self):
        for qty in (0, -1):
            with self.assertRaises(ValueError):
                self.inv.remove("bolt", qty)
        self.assertEqual(self.inv.count("bolt"), 5)


if __name__ == "__main__":
    unittest.main()
