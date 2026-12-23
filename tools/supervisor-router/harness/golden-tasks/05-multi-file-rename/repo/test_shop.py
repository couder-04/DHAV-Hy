import unittest

from shop.cart import Cart
from shop.pricing import calc_total
from shop.receipt import render


class ShopTest(unittest.TestCase):
    def test_calc_total(self):
        self.assertEqual(calc_total([10.0, 5.5], 0.1), 17.05)

    def test_cart_total(self):
        cart = Cart(0.1)
        cart.add(10.0)
        cart.add(5.5)
        self.assertEqual(cart.total(), 17.05)

    def test_receipt(self):
        self.assertEqual(render([10.0, 5.5], 0.1), "10.00\n5.50\ntotal 17.05")


if __name__ == "__main__":
    unittest.main()
