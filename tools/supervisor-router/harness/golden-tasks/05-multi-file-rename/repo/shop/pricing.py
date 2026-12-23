def calc_total(prices, tax_rate):
    """Sum the prices and add tax, rounded to cents."""
    subtotal = sum(prices)
    return round(subtotal * (1 + tax_rate), 2)
