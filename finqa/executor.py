"""Parse and execute FinQA programs using a fixed set of arithmetic and table operations."""

import math
import operator
import re
from collections.abc import Sequence
from dataclasses import dataclass

Value = float | str
Table = Sequence[Sequence[str]]

ARITHMETIC = {
    "add": operator.add,
    "subtract": operator.sub,
    "multiply": operator.mul,
    "divide": operator.truediv,
    "exp": math.pow,
    "greater": lambda a, b: "yes" if a > b else "no",
    "max": max,
    "min": min,
}
AGGREGATES = {
    "table_max": max,
    "table_min": min,
    "table_sum": sum,
    "table_average": lambda row: sum(row) / len(row),
}
_CALL = re.compile(r"([a-z_]+)\s*\((.*)\)", re.IGNORECASE | re.DOTALL)
_REFERENCE = re.compile(r"#[0-9]{1,3}")
_NUMBER = re.compile(r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?%?", re.I)
_MAX_STEPS = 32


class ProgramError(ValueError):
    """The program is malformed or an operation cannot be evaluated."""


@dataclass(frozen=True)
class Step:
    operation: str
    arguments: tuple[str, ...]

    def __str__(self) -> str:
        return f"{self.operation}({', '.join(self.arguments)})"


def parse_number(value: object) -> float:
    if isinstance(value, bool):
        raise ProgramError(f"Invalid number {value!r}")
    text = str(value).strip().lower().replace("−", "-")
    if text == "const_m1":
        return -1.0
    text = text.removeprefix("const_")
    if text.startswith("(") and text.endswith(")"):
        text = "-" + text[1:-1].strip()
    text = re.sub(r"^([+-]?)\s*[$€£]\s*", r"\1", text)
    if not _NUMBER.fullmatch(text):
        raise ProgramError(f"Invalid number {value!r}")
    number = float(text.removesuffix("%").replace(",", ""))
    if not math.isfinite(number):
        raise ProgramError(f"Non-finite number {value!r}")
    return number / 100 if text.endswith("%") else number


def _split_calls(text: str) -> list[str]:
    parts = []
    depth = start = 0
    quoted = False
    for pos, char in enumerate(text):
        if char == '"':
            quoted = not quoted
        if quoted:
            continue
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(text[start:pos].strip())
            start = pos + 1
        if depth < 0 or depth > _MAX_STEPS:
            raise ProgramError("Unbalanced or too deeply nested parentheses")
    if depth or quoted:
        raise ProgramError("Unbalanced parentheses or quotation marks")
    parts.append(text[start:].strip())
    return parts


def _program_text(source: str | Sequence[str]) -> str:
    if isinstance(source, str):
        return re.sub(r"(?:,\s*|\s*)\bEOF\s*$", "", source, flags=re.IGNORECASE).strip()
    if not isinstance(source, (list, tuple)) or not all(isinstance(token, str) for token in source):
        raise ProgramError("Expected a program string or a list of FinQA tokens")
    tokens = [token.strip() for token in source]
    if tokens and tokens[-1].upper() == "EOF":
        tokens.pop()
    if all(_CALL.fullmatch(token) for token in tokens):
        return ", ".join(tokens)

    # FinQA token files use either 'add(' or two separate 'add' and '(' tokens.
    calls = []
    for token in tokens:
        if token == "(":
            if not calls or not isinstance(calls[-1], str):
                raise ProgramError("Unexpected opening parenthesis")
            calls[-1] += "("
        else:
            calls.append(token)
    steps = []
    start = 0
    for pos, token in enumerate(calls):
        if token == ")":
            if pos <= start or not calls[start].endswith("("):
                raise ProgramError("Invalid FinQA token sequence")
            steps.append(calls[start] + ", ".join(calls[start + 1:pos]) + ")")
            start = pos + 1
    if start != len(calls):
        raise ProgramError("Incomplete FinQA token sequence")
    return ", ".join(steps)


def parse_program(source: str | Sequence[str]) -> tuple[Step, ...]:
    """Accept standard FinQA syntax and flatten older nested call syntax."""
    text = _program_text(source)
    if not text or len(text) > 8192:
        raise ProgramError("Program is empty or too long")
    steps: list[Step] = []

    def read_call(call: str) -> str:
        match = _CALL.fullmatch(call)
        if not match:
            raise ProgramError(f"Expected a FinQA operation, got {call!r}")
        operation, body = match.groups()
        operation = operation.lower()
        if operation == "table_access":
            operation = "table"
        if operation in AGGREGATES:
            row, _, placeholder = body.rpartition(",")
            if not row.strip() or placeholder.strip().lower() != "none":
                raise ProgramError(f"{operation} expects a row label and none")
            arguments = (row.strip(), "none")
        elif operation in ARITHMETIC or operation in {"const", "table"}:
            args = _split_calls(body)
            arity = 1 if operation == "const" else 2
            if len(args) != arity or not all(args):
                raise ProgramError(f"{operation} expects {arity} argument(s)")
            arguments = tuple(read_call(arg) if _CALL.fullmatch(arg) else arg for arg in args)
        else:
            raise ProgramError(f"Unknown operation {operation!r}")

        if len(steps) >= _MAX_STEPS:
            raise ProgramError(f"Programs are limited to {_MAX_STEPS} operations")
        steps.append(Step(operation, arguments))
        return f"#{len(steps) - 1}"

    for call in _split_calls(text):
        read_call(call)
    return tuple(steps)


def format_program(steps: Sequence[Step]) -> str:
    return ", ".join(map(str, steps))


def is_reference(argument: str) -> bool:
    return _REFERENCE.fullmatch(argument) is not None


def unquote(text: str) -> str:
    return text[1:-1] if text.startswith('"') and text.endswith('"') else text


def _resolve(argument: str, values: Sequence[Value]) -> float:
    if not _REFERENCE.fullmatch(argument):
        return parse_number(unquote(argument))
    index = int(argument[1:])
    if index >= len(values):
        raise ProgramError(f"{argument} must refer to an earlier step")
    value = values[index]
    if isinstance(value, str):
        raise ProgramError(f"{argument} is a comparison result, which cannot be used as a number")
    return value


def _cell(value: str) -> float:
    text = str(value).strip()
    return parse_number(text if text.startswith("(") else text.split("(", 1)[0])


def apply_step(step: Step, values: Sequence[Value], table: Table) -> Value:
    """Apply one parsed step with the results of its predecessors."""
    operation, arguments = step.operation, step.arguments
    try:
        if operation in AGGREGATES:
            rows = {str(row[0]).strip(): row[1:] for row in table if row}
            label = unquote(arguments[0])
            if not rows.get(label):
                raise ProgramError(f"No values for table row {label!r}")
            result = AGGREGATES[operation]([_cell(cell) for cell in rows[label]])
        elif operation == "const":
            result = _resolve(arguments[0], values)
        elif operation == "table":
            row, column = (_resolve(arg, values) for arg in arguments)
            if not row.is_integer() or not column.is_integer() or min(row, column) < 0:
                raise ProgramError("Table indices must be non-negative integers")
            result = _cell(table[int(row)][int(column)])
        else:
            result = ARITHMETIC[operation](*(_resolve(arg, values) for arg in arguments))
    except (ArithmeticError, IndexError) as error:
        raise ProgramError(f"Cannot evaluate {step}: {error}") from error
    except ValueError as error:
        if isinstance(error, ProgramError):
            raise
        raise ProgramError(f"Cannot evaluate {step}: {error}") from error

    if isinstance(result, str):
        return result
    if not math.isfinite(result):
        raise ProgramError(f"Non-finite result from {step}")
    return float(result)


def execute(steps: Sequence[Step], table: Table = ()) -> Value:
    if not steps:
        raise ProgramError("Program is empty")
    values: list[Value] = []
    for step in steps:
        values.append(apply_step(step, values, table))
    return values[-1]


def program_key(steps: Sequence[Step]) -> tuple:
    """Canonical form for exact match, preserving operation and operand order."""
    return tuple(
        (step.operation, unquote(step.arguments[0]))
        if step.operation in AGGREGATES else
        (step.operation, tuple(
            ("ref", int(arg[1:])) if _REFERENCE.fullmatch(arg) else ("number", parse_number(unquote(arg)))
            for arg in step.arguments
        ))
        for step in steps
    )
