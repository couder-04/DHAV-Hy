from shop.pricing import calc_total


class Cart:
    def __init__(self, tax_rate):
        self.tax_rate = tax_rate
        self.prices = []

    def add(self, price):
        self.prices.append(price)

    def total(self):
        return calc_total(self.prices, self.tax_rate)
