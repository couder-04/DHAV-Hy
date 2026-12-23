def invoice_line(name, cents):
    dollars = cents // 100
    rest = cents % 100
    return "%s: $%d.%02d" % (name, dollars, rest)


def total_line(items):
    cents = sum(amount for _, amount in items)
    dollars = cents // 100
    rest = cents % 100
    return "TOTAL: $%d.%02d" % (dollars, rest)
