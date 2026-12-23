Add a method `remove(name, qty)` to `Inventory` in `inventory.py`.

- It lowers the count of `name` by `qty`.
- It raises `ValueError` if `qty` is not positive.
- It raises `ValueError` if fewer than `qty` are in stock, and the count must
  not change in that case.
- When the count reaches zero, `count(name)` returns 0.

Add tests for it to `test_inventory.py`.
