import tempfile
import unittest
from pathlib import Path

from finqa.data import Example, write_json
from finqa.evaluate import evaluate, evaluate_files


class EvaluatorTest(unittest.TestCase):
    gold = [
        Example("a", "Margin?", (), (), (), "divide(1, 3)", 0.33333),
        Example("b", "Sum?", (), (("profit", "3", "4"),), (), "table_sum(profit, none)", 7),
        Example("c", "Greater?", (), (), (), "greater(7, 4)", "yes"),
    ]

    def test_uses_gold_table_and_executed_answers_with_separate_exact_match(self):
        predictions = [
            {"id": "b", "predicted": ["table_sum(", "profit", "none", ")", "EOF"], "table": []},
            {"id": "a", "predicted_program": "divide(2, 6)", "predicted_answer": "wrong"},
            {"id": "c", "predicted_program": "divide(1, 0)", "predicted_answer": "yes"},
        ]
        result = evaluate(predictions, self.gold)
        self.assertEqual(result["execution_correct"], 2)
        self.assertEqual(result["program_exact_matches"], 1)
        self.assertEqual(result["executable_programs"], 2)
        reordered = evaluate([{"id": "a", "predicted_program": "add(3, 1)"}],
                             [Example("a", "Sum?", (), (), (), "add(1, 3)", 4)])
        self.assertEqual((reordered["program_exact_matches"], reordered["program_equivalent_matches"]), (0, 1))
        self.assertAlmostEqual(result["execution_accuracy"], 2 / 3)

    def test_missing_duplicate_and_unknown_ids(self):
        with self.assertRaisesRegex(ValueError, "Missing predictions for 2 of 3"):
            evaluate([{"id": "a"}], self.gold)
        with self.assertRaisesRegex(ValueError, "Duplicate ID"):
            evaluate([{"id": "a"}, {"id": "a"}], self.gold)
        with self.assertRaisesRegex(ValueError, "unknown prediction ID"):
            evaluate([{"id": "x"}], self.gold, require_full=False)
        result = evaluate([{"id": "c", "predicted_program": "greater(7, 4)"}], self.gold, require_full=False)
        self.assertEqual(result["missing_predictions"], 2)
        self.assertAlmostEqual(result["execution_accuracy"], 1 / 3)
        result = evaluate([{"id": "c", "predicted_program": "greater(7, 4)"}], self.gold, predicted_only=True)
        self.assertEqual((result["examples"], result["missing_predictions"], result["execution_accuracy"]), (1, 0, 1))
        with self.assertRaisesRegex(ValueError, "empty"):
            evaluate([], self.gold, predicted_only=True)

    def test_nested_gold_uses_exe_ans_over_display_answer(self):
        with tempfile.TemporaryDirectory() as directory:
            predictions = Path(directory) / "predictions.json"
            gold = Path(directory) / "test.json"
            write_json(gold, [{"id": "a", "qa": {"answer": "14%", "exe_ans": 0.14464, "program": "divide(8.1, 56)"}}])
            write_json(predictions, [{"id": "a", "predicted_program": "divide(8.1, 56)", "gold_answer": 0.14}])
            self.assertEqual(evaluate_files(predictions, gold)["execution_accuracy"], 1)

    def test_character_spacing_is_explicit_and_preserves_spaces_within_row_names(self):
        gold = [Example("a", "Sum?", (), (("net profit", "3", "4"),), (), "table_sum(net profit, none)", 7)]
        predictions = [{"id": "a", "predicted_program": " ".join(gold[0].program)}]
        self.assertEqual(evaluate(predictions, gold)["executable_programs"], 0)
        result = evaluate(predictions, gold, legacy_character_spacing=True)
        self.assertEqual(result["execution_correct"], 1)
        self.assertEqual(result["legacy_programs_restored"], 1)

    def test_character_spacing_survives_tokenizer_cleanup_before_punctuation(self):
        gold = [Example("a", "Share?", (), (), (), "divide(8.1, 56.0)", 0.14464)]
        spaced = " ".join(gold[0].program).replace(" .", ".").replace(" ,", ",")
        self.assertEqual(spaced, "d i v i d e ( 8. 1,   5 6. 0 )")
        predictions = [{"id": "a", "predicted_program": spaced}]
        self.assertEqual(evaluate(predictions, gold)["executable_programs"], 0)
        result = evaluate(predictions, gold, legacy_character_spacing=True)
        self.assertEqual((result["execution_correct"], result["program_exact_matches"]), (1, 1))

    def test_text_that_is_not_character_spaced_is_left_alone(self):
        gold = [Example("a", "Sum?", (), (), (), "add(1, 2)", 3)]
        for text in ("the sum is add(1, 2)", "a d d(1, 2)", "a d d ( 1 , 2 ) "):
            with self.subTest(text=text):
                result = evaluate([{"id": "a", "predicted_program": text}], gold, legacy_character_spacing=True)
                self.assertEqual(result["executable_programs"], 0)

    def test_missing_gold_file_points_to_the_download_command(self):
        with tempfile.TemporaryDirectory() as directory:
            predictions = Path(directory) / "predictions.json"
            write_json(predictions, [])
            with self.assertRaisesRegex(ValueError, "python -m finqa download"):
                evaluate_files(predictions, Path(directory) / "test.json")
