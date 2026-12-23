from shop import pricing


def render(prices, tax_rate):
    lines = ["%.2f" % price for price in prices]
    lines.append("total %.2f" % pricing.calc_total(prices, tax_rate))
    return "\n".join(lines)
