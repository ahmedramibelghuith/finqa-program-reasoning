"""Read the original FinQA splits and the earlier flattened JSON format."""

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .executor import Table

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Example:
    id: str
    question: str
    pre_text: tuple[str, ...]
    table: Table
    post_text: tuple[str, ...]
    program: str | list[str]
    answer: str | float


def read_json(path: Path):
    with path.open(encoding="utf-8-sig") as file:
        return json.load(file)


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, encoding="utf-8", mode="w", newline="\n", delete=False
    ) as file:
        temporary = Path(file.name)
        try:
            json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.write("\n")
            file.close()
            os.replace(temporary, path)
        finally:
            file.close()
            temporary.unlink(missing_ok=True)


def index_rows(rows: list[dict], description: str) -> dict[str, dict]:
    if not isinstance(rows, list):
        raise ValueError(f"{description} must be a JSON array")
    indexed = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
            raise ValueError(f"{description} contains a row without an example ID")
        if row["id"] in indexed:
            raise ValueError(f"Duplicate ID in {description}: {row['id']}")
        indexed[row["id"]] = row
    return indexed


def _text_lines(text: str | list[str]) -> tuple[str, ...]:
    lines = text.splitlines() if isinstance(text, str) else text
    return tuple(line.strip() for line in lines if line.strip())


def load_examples(path: Path) -> list[Example]:
    if not path.is_file():
        raise ValueError(f"{path} not found. Run 'python -m finqa download' to fetch the FinQA splits")
    rows = index_rows(read_json(path), str(path))
    examples = []
    for example_id, row in rows.items():
        qa = row.get("qa", row)
        if "program" not in qa or ("exe_ans" not in qa and "answer" not in qa):
            raise ValueError(f"Missing FinQA gold labels for {example_id} in {path}")
        examples.append(Example(
            id=example_id,
            question=qa.get("question", ""),
            pre_text=_text_lines(row.get("pre_text") or []),
            table=tuple(tuple(str(cell) for cell in line) for line in row.get("table") or []),
            post_text=_text_lines(row.get("post_text") or []),
            program=qa["program"],
            answer=qa.get("exe_ans", qa.get("answer")),
        ))
    return examples
