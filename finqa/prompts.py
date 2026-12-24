"""Shared prompts, context budgeting, and assistant-only training targets."""

import random
import re
from collections.abc import Sequence
from dataclasses import dataclass

from .data import Example
from .evaluate import answer_key
from .executor import ProgramError, execute, format_program, parse_program

PROGRAM_INSTRUCTION = """Solve the financial question using the report. Respond with exactly two lines:
Program: operation(a, b), operation(#0, c)
Answer: the computed number or yes/no

Use add, subtract, multiply, divide, exp, and greater. The greater operation returns yes or no.
Use table_sum, table_average, table_min, or table_max with a row label and none, for example table_sum(net income, none).
Separate steps with commas. #0 refers to the first step, #1 to the second, and so on. Use literal numbers, percentages, or constants like const_100 and const_m1. Write numeric literals without thousands separators. Report ratios as decimals."""

TOOL_INSTRUCTION = """Solve the financial question using the report and arithmetic tools. On each turn write exactly one line.
Write Program: operation(a, b) to execute one tool and receive its result. You can use add, subtract, multiply, divide, exp, greater, table_sum, table_average, table_min and table_max. For a table aggregate pass the row label and none. You can use #0, #1, and so on to refer to previous tool results. Once the last tool result answers the question, write Answer: followed by the result.

For example, to find the average of 6 and 8, send Program: add(6, 8), wait for #0 = 14, then send Program: divide(#0, 2). After #1 = 7, send Answer: 7."""

Message = dict[str, str]


@dataclass
class Chat:
    messages: list[Message]
    input_ids: list[int]
    context_trimmed: bool


def chat_ids(tokenizer, messages: Sequence[Message], *, generation: bool) -> list[int]:
    return tokenizer.apply_chat_template(
        list(messages), tokenize=True, add_generation_prompt=generation, return_dict=False
    )


def stop_token_ids(tokenizer) -> list[int]:
    stops = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []
    added = tokenizer.get_added_vocab()
    for token in ("<|eot_id|>", "<|end_of_text|>", "<|eom_id|>"):
        if token in added:
            stops.append(added[token])
    if not stops:
        raise ValueError("The tokenizer has no conversation stop token")
    return list(dict.fromkeys(stops))


def _render_table_row(row: Sequence[str]) -> str:
    return "| " + " | ".join(cell.replace("\n", " ").replace("|", "\\|") for cell in row) + " |"


def fit_chat(
    tokenizer,
    example: Example,
    budget: int,
    *,
    instruction: str = PROGRAM_INSTRUCTION,
    history: Sequence[Message] = (),
    followups: Sequence[Message] = (),
    feedback: str = "",
    completion: str | None = None,
) -> Chat:
    if not example.question:
        raise ValueError(f"Example {example.id} is missing its question")

    header = _render_table_row(example.table[0]) if example.table else ""
    content = [
        *(("Report text before the table", line) for line in example.pre_text),
        *(("Table", _render_table_row(row)) for row in example.table[1:]),
        *(("Report text after the table", line) for line in example.post_text),
    ]

    def render(indices: Sequence[int]) -> Chat:
        sections = {"Report text before the table": [], "Table": [], "Report text after the table": []}
        if header:
            sections["Table"].append(header)
        for index in sorted(indices):
            section, line = content[index]
            sections[section].append(line)
        parts = [instruction, f"Question: {example.question}"]
        parts.extend(f"{section}:\n" + "\n".join(lines) for section, lines in sections.items() if lines)
        if feedback:
            parts.append(f"Feedback on the previous program: {feedback}")
        messages = [*history, {"role": "user", "content": "\n\n".join(parts)}, *followups]
        if completion is not None:
            messages.append({"role": "assistant", "content": completion})
        ids = chat_ids(tokenizer, messages, generation=completion is None)
        return Chat(messages, ids, len(indices) != len(content))

    complete = render(range(len(content)))
    if len(complete.input_ids) <= budget:
        return complete

    # Rank report lines using the question alone and preserve their document order.
    question_words = set(re.findall(r"\w{3,}", example.question.lower()))
    order = sorted(range(len(content)), key=lambda index: -len(
        question_words.intersection(re.findall(r"\w{3,}", content[index][1].lower()))
    ))
    best = render([])
    if len(best.input_ids) > budget:
        raise ValueError(f"Question, table header and chat turns exceed the token budget for {example.id}")
    low, high = 1, len(order) - 1
    while low <= high:
        middle = (low + high) // 2
        candidate = render(order[:middle])
        if len(candidate.input_ids) <= budget:
            best = candidate
            low = middle + 1
        else:
            high = middle - 1
    return best


def valid_supervision(examples: Sequence[Example]) -> tuple[list[tuple[Example, str]], list[dict]]:
    valid, excluded = [], []
    for example in examples:
        try:
            steps = parse_program(example.program)
            target = answer_key(example.answer)
            if answer_key(execute(steps, example.table)) != target:
                raise ProgramError("Gold program and execution answer disagree")
        except ProgramError as error:
            excluded.append({"id": example.id, "reason": str(error)})
            continue
        valid.append((example, f"Program: {format_program(steps)}\nAnswer: {target}"))
    return valid, excluded


def supervised_features(tokenizer, example: Example, completion: str, max_length: int) -> tuple[dict, bool]:
    chat = fit_chat(tokenizer, example, max_length, completion=completion)
    prompt = chat_ids(tokenizer, chat.messages[:-1], generation=True)
    input_ids = chat.input_ids
    boundary = len(prompt)
    if input_ids[:boundary] != prompt:
        # A token at the text boundary can merge with the start of the completion.
        prefix = tokenizer.apply_chat_template(chat.messages[:-1], tokenize=False, add_generation_prompt=True)
        rendered = tokenizer.apply_chat_template(chat.messages, tokenize=False, add_generation_prompt=False)
        if not rendered.startswith(prefix):
            raise ValueError(f"The chat template changes the prompt when adding the completion for {example.id}")
        encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
        boundary = next(index for index, (_, stop) in enumerate(encoded.offset_mapping) if stop > len(prefix))
    if boundary >= len(input_ids) - 1 or input_ids[-1] not in stop_token_ids(tokenizer):
        raise ValueError(f"The assistant completion for {example.id} must include a final stop token")
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": [-100] * boundary + input_ids[boundary:],
    }, chat.context_trimmed


def few_shot_examples(examples: Sequence[Example], count: int, selection: str, seed: int) -> list[tuple[Example, str]]:
    if not count:
        return []
    pool, _ = valid_supervision(examples)
    random.Random(seed).shuffle(pool)
    if count > len(pool):
        raise ValueError(f"Only {len(pool)} valid training examples for {count}-shot inference")
    if selection == "random":
        return pool[:count]

    # Choose across distinct first operations before repeating an operation family.
    chosen, remaining, operations = [], [], set()
    for example, target in pool:
        first = parse_program(example.program)[0].operation
        if first in operations:
            remaining.append((example, target))
        else:
            operations.add(first)
            chosen.append((example, target))
    return (chosen + remaining)[:count]


def parse_response(text: str) -> tuple[str, str]:
    program = answer = ""
    for line in text.splitlines():
        line = line.strip().strip("`")
        label, _, value = line.partition(":")
        if label.lower() == "program" and not program:
            program = value.strip().strip("`")
        elif label.lower() == "answer" and not answer:
            answer = value.strip()
    if not program:
        first = next((line.strip() for line in text.splitlines() if line.strip() and not line.startswith("```")), "")
        if re.match(r"^[a-z_]+\s*\(", first, re.IGNORECASE):
            program = first
    return program, answer
