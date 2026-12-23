import unittest

from report import invoice_line, total_line


class ReportTest(unittest.TestCase):
    def test_invoice_line(self):
        self.assertEqual(invoice_line("Tea", 1205), "Tea: $12.05")

    def test_invoice_line_under_a_dollar(self):
        self.assertEqual(invoice_line("Gum", 7), "Gum: $0.07")

    def test_total_line(self):
        self.assertEqual(total_line([("Tea", 1205), ("Gum", 7)]), "TOTAL: $12.12")

    def test_total_line_empty(self):
        self.assertEqual(total_line([]), "TOTAL: $0.00")


if __name__ == "__main__":
    unittest.main()
