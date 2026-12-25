import unittest

from finqa.analysis import CATEGORIES, analyze
from finqa.data import Example


class AnalysisTest(unittest.TestCase):
    def outcome(self, program, gold="subtract(9, 4), divide(#0, 4)", answer=1.25):
        result = analyze([{"id": "a", "predicted_program": program}], [Example("a", "Q?", (), (), (), gold, answer)])
        self.assertEqual(sum(result["outcomes"].values()), 1)
        return next(name for name, count in result["outcomes"].items() if count)

    def test_each_error_type(self):
        cases = {
            "subtract(9, 4), divide(#0, 4)": "correct",
            "the answer is 1.25": "invalid_program",
            "divide(9, 0)": "execution_error",
            "subtract(9, 4), divide(#0, 4), multiply(#1, 100)": "wrong_scale",
            "subtract(4, 9), divide(#0, 4)": "wrong_order",
            "subtract(8, 4), divide(#0, 4)": "wrong_inputs",
            "add(9, 4), divide(#0, 4)": "wrong_operations",
            "add(8, 3)": "wrong_operations_and_inputs",
        }
        self.assertEqual(set(cases.values()), set(CATEGORIES))
        for program, expected in cases.items():
            with self.subTest(program=program):
                self.assertEqual(self.outcome(program), expected)
        self.assertEqual(self.outcome("add(1, 2)", "greater(1, 2)", "no"), "wrong_operations")

    def test_stated_answers_are_compared_with_executed_programs(self):
        gold = [Example(name, "Q?", (), (), (), "divide(1, 3)", 0.33333) for name in "abcd"]
        predictions = [
            {"id": "a", "predicted_program": "divide(1, 3)", "predicted_answer": "0.333"},
            {"id": "b", "predicted_program": "divide(1, 3)", "predicted_answer": "0.4"},
            {"id": "c", "predicted_program": "divide(1, 4)", "predicted_answer": "33.3%"},
            {"id": "d", "predicted_program": "divide(1, 0)", "predicted_answer": "unknown"},
        ]
        arithmetic = analyze(predictions, gold)["arithmetic"]
        self.assertEqual(arithmetic["stated_answer_correct"], 2)
        self.assertEqual(arithmetic["executed_program_correct"], 2)
        self.assertEqual(arithmetic["fixed_by_execution"], 1)
        self.assertEqual(arithmetic["broken_by_execution"], 1)
