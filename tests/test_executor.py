import unittest

from finqa.executor import ProgramError, execute, format_program, parse_program, program_key


class ExecutorTest(unittest.TestCase):
    def test_arithmetic_references_constants_percent_and_comparison(self):
        steps = parse_program("subtract(3.2, const_m1), multiply(#0, 25%), exp(#1, const_2), greater(#2, 1)")
        self.assertEqual(execute(steps), "yes")
        self.assertEqual(execute(parse_program("greater(1, 1)")), "no")
        self.assertAlmostEqual(execute(parse_program("add(1, 3), divide(#0, -2.0)")), -2)

    def test_official_tokens_and_nested_legacy_syntax(self):
        expected = "subtract(150, 100), divide(#0, 100)"
        tokens = ["subtract(", "150", "100", ")", "divide", "(", "#0", "100", ")", "EOF"]
        for program in (tokens, "divide(subtract(150, 100), 100)", expected + ", EOF"):
            steps = parse_program(program)
            self.assertEqual(format_program(steps), expected)
            self.assertEqual(execute(steps), 0.5)

    def test_table_operations_and_cell_normalization(self):
        table = [["row", "2021", "2022"], ["income, net", "$ 1,200 (4)", "(200)"], ["margin", "3%", "7%"]]
        cases = {
            "table_max(income, net, none)": 1200,
            "table_min(income, net, none)": -200,
            "table_sum(\"income, net\", none)": 1000,
            "table_average(margin, none)": 0.05,
            "table_access(1, 2)": -200,
        }
        for program, answer in cases.items():
            with self.subTest(program=program):
                self.assertAlmostEqual(execute(parse_program(program), table), answer)

    def test_invalid_programs_fail_without_returning_a_partial_result(self):
        invalid = [
            "", "add(1, 2) followed by prose", "add(1, 2),", "add(1)", "add(1, 2, 3)",
            "subtract(1, #0)", "subtract(1, 2), add(#1, 3)", "divide(1, 0)", "exp(1000, 1000)",
            "greater(2, 1), add(#0, 1)", "add(1, 1e999)", "add(one, 2)", "table_sum(unknown, none)",
            "table(0, -1)", "print(2)", ["subtract(", "150", "100"],
        ]
        for program in invalid:
            with self.subTest(program=program), self.assertRaises(ProgramError):
                execute(parse_program(program), [["1", "2"]])

    def test_exact_key_normalizes_literals_and_spacing_but_preserves_operand_order(self):
        key = program_key(parse_program(" ADD( const_100 , 0.050 ) "))
        self.assertEqual(key, program_key(parse_program("add(100, 5%)")))
        self.assertNotEqual(key, program_key(parse_program("add(5%, 100)")))
