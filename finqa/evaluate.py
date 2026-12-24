"""Score saved FinQA predictions against the labelled split by example ID."""

from collections.abc import Sequence
from pathlib import Path

from .data import Example, index_rows, load_examples, read_json
from .executor import ProgramError, Value, execute, parse_number, parse_program, program_key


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


def evaluate(
    predictions: list[dict],
    gold: Sequence[Example],
    *,
    require_full: bool = True,
    legacy_character_spacing: bool = False,
) -> dict:
    indexed = index_rows(predictions, "predictions")
    references = {example.id: example for example in gold}
    if not gold or len(references) != len(gold):
        raise ValueError("The gold split must be nonempty and contain unique IDs")
    extra = indexed.keys() - references.keys()
    missing = references.keys() - indexed.keys()
    if extra:
        raise ValueError(f"{len(extra)} unknown prediction ID(s), including {min(extra)!r}")
    if missing and require_full:
        raise ValueError(f"Missing predictions for {len(missing)} of {len(gold)} examples, including {min(missing)!r}")

    executable = execution_correct = exact = restored = 0
    for example in gold:
        try:
            expected_answer = answer_key(example.answer)
            expected_program = program_key(parse_program(example.program))
        except ProgramError as error:
            raise ValueError(f"Invalid gold label for {example.id}: {error}") from error

        row = indexed.get(example.id, {})
        source = row.get("predicted_program", row.get("predicted", ""))
        try:
            steps = parse_program(source)
        except ProgramError:
            repaired = _restore_character_spacing(source) if legacy_character_spacing else source
            if repaired == source:
                continue
            try:
                steps = parse_program(repaired)
            except ProgramError:
                continue
            restored += 1
        try:
            value = execute(steps, example.table)
        except ProgramError:
            continue
        executable += 1
        execution_correct += answer_key(value) == expected_answer
        exact += program_key(steps) == expected_program

    total = len(gold)
    return {
        "examples": total,
        "predictions": len(indexed),
        "missing_predictions": len(missing),
        "executable_programs": executable,
        "execution_correct": execution_correct,
        "program_exact_matches": exact,
        "execution_accuracy": execution_correct / total,
        "program_exact_match": exact / total,
        "executable_rate": executable / total,
        "legacy_programs_restored": restored,
    }


def evaluate_files(predictions: Path, gold: Path, **options) -> dict:
    return evaluate(read_json(predictions), load_examples(gold), **options)
