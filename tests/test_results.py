import tempfile
import unittest
from pathlib import Path

from finqa.analysis import analyze_files
from finqa.data import ROOT
from finqa.evaluate import evaluate_files
from finqa.site import build_site

GOLD = ROOT / "data" / "test.json"
LLAMA, MISTRAL = "llama-3-8b-instruct", "mistral-7b-instruct-v0.2"


@unittest.skipUnless(GOLD.is_file(), "run 'python -m finqa download' to check the published results")
class PublishedResultsTest(unittest.TestCase):
    def test_execution_accuracy_matches_the_readme(self):
        published = {
            LLAMA: {"icl-0shot": 0.4, "icl-3shot": 2.0, "icl-5shot": 3.2, "lora": 45.3},
            MISTRAL: {"icl-0shot": 0.8, "icl-3shot": 12.4, "icl-5shot": 15.0, "lora": 45.3},
        }
        for model, scores in published.items():
            for variant, expected in scores.items():
                with self.subTest(model=model, variant=variant):
                    result = evaluate_files(ROOT / "results" / model / f"{variant}.json", GOLD, predicted_only=True)
                    self.assertEqual(result["examples"], 1147 if variant == "lora" else 500)
                    self.assertEqual(round(100 * result["execution_accuracy"], 1), expected)

    def test_committed_chart_and_demo_data_are_up_to_date(self):
        with tempfile.TemporaryDirectory() as directory:
            for built in build_site(Path(directory)):
                name = built.relative_to(directory)
                with self.subTest(file=str(name)):
                    self.assertEqual(built.read_bytes(), (ROOT / "docs" / name).read_bytes())

    def test_lora_analysis_matches_the_readme(self):
        published = {
            LLAMA: (31.7, 46.1, [520, 2, 5, 15, 6, 329, 8, 262]),
            MISTRAL: (29.4, 45.9, [520, 10, 4, 14, 10, 317, 15, 257]),
        }
        for model, (stated, executed, counts) in published.items():
            with self.subTest(model=model):
                result = analyze_files(ROOT / "results" / model / "lora.json", GOLD)
                arithmetic = result["arithmetic"]
                self.assertEqual(round(100 * arithmetic["stated_answer_accuracy"], 1), stated)
                self.assertEqual(round(100 * arithmetic["executed_program_accuracy"], 1), executed)
                self.assertEqual(list(result["outcomes"].values()), counts)
