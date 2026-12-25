"""Generate the README chart and the data files behind the web demo in docs/."""

import json
import re
from pathlib import Path

from .analysis import categorize
from .data import ROOT, load_examples, read_json
from .evaluate import Outcome, evaluate, outcomes
from .executor import ProgramError, Step, Table, Value, apply_step, format_program

MODELS = (("llama-3-8b-instruct", "Llama 3 8B"), ("mistral-7b-instruct-v0.2", "Mistral 7B"))
METHODS = (("icl-0shot", "0-shot"), ("icl-3shot", "3-shot"), ("icl-5shot", "5-shot"), ("lora", "LoRA"))
REPORTS_PER_FILE = 50
THEMES = {
    "light": {"surface": "#ffffff", "ink": "#191919", "muted": "#666666", "line": "#e7e7e7",
              "series": ("#257de0", "#f47230")},
    "dark": {"surface": "#191919", "ink": "#efefef", "muted": "#9c9c9c", "line": "#303030",
             "series": ("#338ced", "#e76624")},
}


def chart_scores(results: Path, gold: Path) -> list[tuple[str, list[float]]]:
    """Execution accuracy of every method on the questions that all methods answered."""
    examples = load_examples(gold)
    files = {(model, method): read_json(results / model / f"{method}.json")
             for model, _ in MODELS for method, _ in METHODS}
    shared = set.intersection(*({row["id"] for row in rows} for rows in files.values()))
    subset = [example for example in examples if example.id in shared]
    return [(label, [
        100 * evaluate([row for row in files[model, method] if row["id"] in shared], subset)["execution_accuracy"]
        for model, _ in MODELS
    ]) for method, label in METHODS]


def render_chart(scores: list[tuple[str, list[float]]], theme: str) -> str:
    colors = THEMES[theme]
    left, scale, bar, gap, group = 96, 12, 18, 2, 58
    height = 104 + group * len(scores)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="760" height="{height}" viewBox="0 0 760 {height}" role="img" '
        'aria-labelledby="title" font-family="system-ui, -apple-system, \'Segoe UI\', Helvetica, Arial, sans-serif">',
        '<title id="title">Execution accuracy by method: '
        + "; ".join(f"{label} " + ", ".join(f"{name} {value:.1f}%" for (_, name), value in zip(MODELS, values))
                    for label, values in scores) + "</title>",
        f'<rect width="760" height="{height}" rx="8" fill="{colors["surface"]}"/>',
        f'<text x="24" y="34" font-size="17" font-weight="600" fill="{colors["ink"]}">'
        "Fine-tuning beats few-shot prompting</text>",
        f'<text x="24" y="56" font-size="13" fill="{colors["muted"]}">'
        "Execution accuracy on the same 500 FinQA test questions</text>",
    ]
    for index, (_, name) in enumerate(MODELS):
        x = 548 + index * 102
        parts.append(f'<rect x="{x}" y="25" width="10" height="10" rx="2" fill="{colors["series"][index]}"/>')
        parts.append(f'<text x="{x + 16}" y="34" font-size="13" fill="{colors["muted"]}">{name}</text>')
    top = 84
    for row, (label, values) in enumerate(scores):
        y = top + row * group
        parts.append(f'<text x="{left - 14}" y="{y + bar + gap / 2 + 5:g}" font-size="14" text-anchor="end" '
                     f'fill="{colors["ink"]}">{label}</text>')
        for index, value in enumerate(values):
            bar_y, width = y + index * (bar + gap), value * scale
            radius = min(4, width / 2)
            parts.append(
                f'<path d="M{left} {bar_y}h{width - radius:.1f}q{radius:.1f} 0 {radius:.1f} {radius:.1f}'
                f'v{bar - 2 * radius:.1f}q0 {radius:.1f} -{radius:.1f} {radius:.1f}H{left}z" '
                f'fill="{colors["series"][index]}"/>')
            parts.append(f'<text x="{left + width + 8:.1f}" y="{bar_y + 14}" font-size="13" '
                         f'fill="{colors["ink"]}">{value:.1f}%</text>')
    parts.append(f'<path d="M{left - .5} {top - 6}V{top + group * len(scores) - 12}" stroke="{colors["line"]}"/>')
    return "\n".join([*parts, "</svg>", ""])


def _trace(steps: tuple[Step, ...], table: Table) -> list[dict]:
    """Each step with its result. Execution stops at the first step that fails."""
    values: list[Value] = []
    trace = []
    for step in steps:
        entry = {"op": step.operation, "args": list(step.arguments)}
        trace.append(entry)
        if len(values) < len(trace) - 1:
            continue
        try:
            values.append(apply_step(step, values, table))
            entry["value"] = values[-1]
        except ProgramError as error:
            entry["error"] = str(error)
    return trace


def _prediction(outcome: Outcome) -> dict:
    prediction = {
        "outcome": categorize(outcome),
        "program": format_program(outcome.steps) if outcome.steps else outcome.row.get("predicted_program", ""),
        "written": outcome.row.get("predicted_answer", ""),
    }
    if outcome.steps:
        prediction["steps"] = _trace(outcome.steps, outcome.example.table)
    return prediction


def demo_files(results: Path, gold: Path) -> dict[str, str]:
    raw = {row["id"]: row for row in read_json(gold)}
    scored = [outcomes(read_json(results / model / "lora.json"), load_examples(gold)) for model, _ in MODELS]
    index, reports = [], []
    for predictions in zip(*scored):
        first = predictions[0]
        row = raw[first.example.id]
        # A few FinQA questions contain a literal backslash-n where a line break was meant.
        question = " ".join(re.sub(r"\\+n", " ", first.example.question).split())
        index.append([first.example.id, question, [categorize(item) for item in predictions]])
        reports.append({
            "answer": first.answer,
            "steps": _trace(first.gold_steps, first.example.table),
            "before": row["pre_text"], "table": row["table"], "after": row["post_text"],
            "evidence": sorted(row["qa"]["gold_inds"]),
            "predictions": [_prediction(item) for item in predictions],
        })
    files = {"index.json": {"models": [name for _, name in MODELS], "perFile": REPORTS_PER_FILE, "questions": index}}
    for start in range(0, len(reports), REPORTS_PER_FILE):
        files[f"reports-{start // REPORTS_PER_FILE}.json"] = reports[start:start + REPORTS_PER_FILE]
    return {name: json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
            for name, data in files.items()}


def build_site(output: Path, results: Path = ROOT / "results", gold: Path = ROOT / "data" / "test.json") -> list[Path]:
    scores = chart_scores(results, gold)
    contents = {f"results-{theme}.svg": render_chart(scores, theme) for theme in THEMES}
    contents.update({f"data/{name}": text for name, text in demo_files(results, gold).items()})
    written = []
    for name, text in contents.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
        written.append(path)
    return written
