"""Decide whether two programs compute the same formula, such as add(a, b) and add(b, a).

Every distinct literal stands for an unknown, so programs match only when they agree for any input values, not
because these particular numbers happen to give the same result. Each unknown is mapped to a fixed pseudorandom
element of a large prime field, where equal formulas always agree and different ones collide with negligible
probability.
"""

import hashlib
from collections.abc import Sequence

from .executor import AGGREGATES, ProgramError, Step, is_reference, parse_number, unquote

_PRIME = 2 ** 255 - 19


def _unknown(*key) -> int:
    return int.from_bytes(hashlib.sha512(repr(key).encode()).digest(), "big") % _PRIME


def formula_key(steps: Sequence[Step]) -> int | None:
    """Fingerprint of the formula behind the last step, or None when it always divides by zero."""
    if not steps:
        raise ProgramError("Program is empty")
    values: list[int] = []

    def resolve(argument: str) -> int:
        if not is_reference(argument):
            return _unknown("number", parse_number(unquote(argument)) + 0.0)
        index = int(argument[1:])
        if index >= len(values):
            raise ProgramError(f"{argument} must refer to an earlier step")
        return values[index]

    for step in steps:
        if step.operation in AGGREGATES:
            values.append(_unknown(step.operation, unquote(step.arguments[0])))
            continue
        arguments = [resolve(argument) for argument in step.arguments]
        if step.operation == "const":
            value = arguments[0]
        elif step.operation == "add":
            value = sum(arguments) % _PRIME
        elif step.operation == "subtract":
            value = (arguments[0] - arguments[1]) % _PRIME
        elif step.operation == "multiply":
            value = arguments[0] * arguments[1] % _PRIME
        elif step.operation == "divide":
            if not arguments[1]:
                return None
            value = arguments[0] * pow(arguments[1], -1, _PRIME) % _PRIME
        else:
            # exp, greater, table, min and max have no field equivalent, so compare them by their inputs.
            value = _unknown(step.operation, *(sorted(arguments) if step.operation in ("max", "min") else arguments))
        values.append(value)
    return values[-1]


def equivalent(first: Sequence[Step], second: Sequence[Step]) -> bool:
    key = formula_key(first)
    return key is not None and key == formula_key(second)
