"""Explain a prediction file: does running the program help, and why do the remaining programs fail?"""

from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from .data import Example, load_examples, read_json
from .evaluate import Outcome, answer_key, outcomes
from .executor import AGGREGATES, ProgramError, Step, Value, is_reference, parse_number, unquote

# Models round the answers they write, so both sides of the comparison get the same relative tolerance.
TOLERANCE = 0.005
CATEGORIES = (
    "correct", "invalid_program", "execution_error", "wrong_scale", "wrong_order",
    "wrong_inputs", "wrong_operations", "wrong_operations_and_inputs",
)


def close(value: Value | None, expected: Value) -> bool:
    if value is None or isinstance(value, str) or isinstance(expected, str):
        return value == expected
    return abs(value - expected) <= max(TOLERANCE * abs(expected), 1e-5)


def stated_answer(row: dict) -> Value | None:
    try:
        return answer_key(row.get("predicted_answer", ""))
    except ProgramError:
        return None


def _inputs(steps: Sequence[Step]) -> Counter:
    return Counter(
        unquote(argument) if step.operation in AGGREGATES else parse_number(unquote(argument))
        for step in steps
        for argument in (step.arguments[:1] if step.operation in AGGREGATES else step.arguments)
        if not is_reference(argument)
    )


def categorize(outcome: Outcome) -> str:
    """Give each prediction the first category that applies, in the order of CATEGORIES."""
    if outcome.correct:
        return "correct"
    if outcome.steps is None:
        return "invalid_program"
    if outcome.value is None:
        return "execution_error"
    if not isinstance(outcome.value, str) and not isinstance(outcome.answer, str) and outcome.answer:
        if any(close(outcome.value * factor, outcome.answer) for factor in (100, 0.01)):
            return "wrong_scale"
    same_operations = [step.operation for step in outcome.steps] == [step.operation for step in outcome.gold_steps]
    same_inputs = _inputs(outcome.steps) == _inputs(outcome.gold_steps)
    if same_operations:
        return "wrong_order" if same_inputs else "wrong_inputs"
    return "wrong_operations" if same_inputs else "wrong_operations_and_inputs"


def analyze(predictions: list[dict], gold: Sequence[Example], **options) -> dict:
    results = outcomes(predictions, gold, **options)
    total = len(results)
    stated = [close(stated_answer(result.row), result.answer) for result in results]
    executed = [close(result.value, result.answer) for result in results]
    counts = Counter(map(categorize, results))
    return {
        "examples": total,
        "arithmetic": {
            "relative_tolerance": TOLERANCE,
            "stated_answer_correct": sum(stated),
            "executed_program_correct": sum(executed),
            "fixed_by_execution": sum(ran and not wrote for wrote, ran in zip(stated, executed)),
            "broken_by_execution": sum(wrote and not ran for wrote, ran in zip(stated, executed)),
            "stated_answer_accuracy": sum(stated) / total,
            "executed_program_accuracy": sum(executed) / total,
        },
        "outcomes": {name: counts[name] for name in CATEGORIES},
    }


def analyze_files(predictions: Path, gold: Path, **options) -> dict:
    return analyze(read_json(predictions), load_examples(gold), **options)
