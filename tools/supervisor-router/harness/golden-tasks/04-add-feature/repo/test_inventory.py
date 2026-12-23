import unittest

from inventory import Inventory


class InventoryTest(unittest.TestCase):
    def test_add_and_count(self):
        inv = Inventory()
        inv.add("bolt", 3)
        inv.add("bolt", 2)
        self.assertEqual(inv.count("bolt"), 5)

    def test_count_unknown_is_zero(self):
        self.assertEqual(Inventory().count("nut"), 0)

    def test_add_rejects_non_positive(self):
        with self.assertRaises(ValueError):
            Inventory().add("bolt", 0)


if __name__ == "__main__":
    unittest.main()
