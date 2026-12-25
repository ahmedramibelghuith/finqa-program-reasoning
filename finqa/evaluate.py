"""Score saved FinQA predictions against the labelled split by example ID."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .data import Example, index_rows, load_examples, read_json
from .equivalence import equivalent
from .executor import ProgramError, Step, Value, execute, parse_number, parse_program, program_key


def answer_key(answer: object) -> Value:
    if isinstance(answer, str) and answer.strip().lower() in {"yes", "no"}:
        return answer.strip().lower()
    return round(parse_number(answer), 5)


def _restore_character_spacing(program):
    """Undo a space between every character, including after tokenizer clean-up.

    Some tokenizers drop the space before punctuation when decoding, which turns "8 . 1 ,   5" into "8. 1,   5".
    """
    if not isinstance(program, str) or len(program) < 3 or " " not in program:
        return program
    characters = [program[0]]
    position = 1
    while position < len(program):
        if program[position] == " ":
            position += 1
            if position == len(program):
                return program
        elif program[position] not in ".,?!":
            return program
        characters.append(program[position])
        position += 1
    return "".join(characters)


@dataclass(frozen=True)
class Outcome:
    """One gold example with its parsed prediction. steps or value is None when parsing or execution failed."""

    example: Example
    row: dict
    answer: Value
    gold_steps: tuple[Step, ...]
    steps: tuple[Step, ...] | None
    value: Value | None
    restored: bool

    @property
    def correct(self) -> bool:
        return self.value is not None and answer_key(self.value) == self.answer


def _parse_prediction(source, legacy_character_spacing: bool) -> tuple[tuple[Step, ...] | None, bool]:
    try:
        return parse_program(source), False
    except ProgramError:
        repaired = _restore_character_spacing(source) if legacy_character_spacing else source
        if repaired == source:
            return None, False
    try:
        return parse_program(repaired), True
    except ProgramError:
        return None, False


def outcomes(
    predictions: list[dict],
    gold: Sequence[Example],
    *,
    require_full: bool = True,
    predicted_only: bool = False,
    legacy_character_spacing: bool = False,
) -> list[Outcome]:
    """Match predictions to gold examples by ID, then parse and execute each one."""
    indexed = index_rows(predictions, "predictions")
    references = {example.id: example for example in gold}
    if not gold or len(references) != len(gold):
        raise ValueError("The gold split must be nonempty and contain unique IDs")
    extra = indexed.keys() - references.keys()
    missing = references.keys() - indexed.keys()
    if extra:
        raise ValueError(f"{len(extra)} unknown prediction ID(s), including {min(extra)!r}")
    if missing and require_full and not predicted_only:
        raise ValueError(f"Missing predictions for {len(missing)} of {len(gold)} examples, including {min(missing)!r}")

    if predicted_only:
        gold = [example for example in gold if example.id in indexed]
        if not gold:
            raise ValueError("The prediction file is empty")
    results = []
    for example in gold:
        try:
            answer = answer_key(example.answer)
            gold_steps = parse_program(example.program)
        except ProgramError as error:
            raise ValueError(f"Invalid gold label for {example.id}: {error}") from error
        row = indexed.get(example.id, {})
        source = row.get("predicted_program", row.get("predicted", ""))
        steps, restored = _parse_prediction(source, legacy_character_spacing)
        value = None
        if steps is not None:
            try:
                value = execute(steps, example.table)
            except ProgramError:
                pass
        results.append(Outcome(example, row, answer, gold_steps, steps, value, restored))
    return results


def evaluate(predictions: list[dict], gold: Sequence[Example], **options) -> dict:
    results = outcomes(predictions, gold, **options)
    executable = [result for result in results if result.value is not None]
    correct = sum(result.correct for result in executable)
    exact = sum(program_key(result.steps) == program_key(result.gold_steps) for result in executable)
    same_formula = sum(equivalent(result.steps, result.gold_steps) for result in executable)
    total = len(results)
    return {
        "examples": total,
        "predictions": len(predictions),
        "missing_predictions": total - len(predictions),
        "executable_programs": len(executable),
        "execution_correct": correct,
        "program_equivalent_matches": same_formula,
        "program_exact_matches": exact,
        "execution_accuracy": correct / total,
        "program_equivalence": same_formula / total,
        "program_exact_match": exact / total,
        "executable_rate": len(executable) / total,
        "legacy_programs_restored": sum(result.restored for result in results),
    }


def evaluate_files(predictions: Path, gold: Path, **options) -> dict:
    return evaluate(read_json(predictions), load_examples(gold), **options)
