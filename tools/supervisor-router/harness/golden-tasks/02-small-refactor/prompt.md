`invoice_line` and `total_line` in `report.py` both contain the same money
formatting. Extract it into a function `format_money(cents)` that returns a
string such as `$12.05`, and use it in both. Behaviour must not change.
Do not change the tests.
