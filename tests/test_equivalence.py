import unittest

from finqa.equivalence import equivalent
from finqa.executor import parse_program


class EquivalenceTest(unittest.TestCase):
    def check(self, expected, pairs):
        for first, second in pairs:
            with self.subTest(first=first, second=second):
                self.assertIs(equivalent(parse_program(first), parse_program(second)), expected)
                self.assertIs(equivalent(parse_program(second), parse_program(first)), expected)

    def test_same_formula_written_differently(self):
        self.check(True, [
            ("add(1, 2)", "add(2, 1)"),
            ("add(1, 2), add(#0, 3)", "add(2, 3), add(1, #0)"),
            ("subtract(9, 4), divide(#0, 4)", "divide(9, 4), divide(4, 4), subtract(#0, #1)"),
            ("divide(6, 3), multiply(#0, const_100)", "multiply(6, 100), divide(#0, 3)"),
            ("add(5%, 1)", "add(1, 0.05)"),
            ("add(7, 8), subtract(5, 3)", "subtract(5, 3)"),
            ("table_sum(net income, none), divide(#0, 2)", 'table_sum("net income", none), divide(#0, 2)'),
        ])

    def test_different_formulas_with_or_without_the_same_result(self):
        self.check(False, [
            ("subtract(5, 3)", "subtract(3, 5)"),
            ("divide(5, 3)", "divide(3, 5)"),
            ("add(2, 2)", "multiply(2, 2)"),
            ("add(1, 3)", "add(2, 2)"),
            ("greater(5, 3)", "greater(3, 5)"),
            ("exp(2, 3)", "exp(3, 2)"),
            ("table_sum(profit, none)", "table_average(profit, none)"),
            ("table_max(profit, none)", "table_max(revenue, none)"),
            ("subtract(1, 1), divide(5, #0)", "subtract(2, 2), divide(6, #0)"),
        ])
