"""Command line for data download, planning, training, inference, evaluation, and error analysis."""

import argparse
import json
from pathlib import Path

from .analysis import analyze_files
from .config import DEFAULT_CONFIG, TRAIN_METHODS, load_config, variants
from .data import ROOT, write_json
from .download import download
from .evaluate import evaluate_files
from .site import build_site
from .workflow import plan, run


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="FinQA program generation experiments")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("site", help="Rebuild the README chart and the web demo data in docs/")
    commands.add_parser("download", help="Fetch and verify the official FinQA splits into data/")
    for name, help_text in (
        ("evaluate", "Score a saved prediction file on CPU"),
        ("analyze", "Compare stated answers with executed programs and count error types on CPU"),
    ):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("predictions", type=Path)
        sub.add_argument("--gold", type=Path, default=ROOT / "data" / "test.json")
        sub.add_argument("--output", type=Path, help="Save the result as JSON")
        coverage = sub.add_mutually_exclusive_group()
        coverage.add_argument("--allow-partial", action="store_true", help="Count missing predictions as incorrect")
        coverage.add_argument("--predicted-only", action="store_true", help="Score only the questions in the file")
        sub.add_argument("--legacy-character-spacing", action="store_true",
                         help="Decode legacy character-spaced programs")

    check = commands.add_parser("plan", help="Validate the dataset and list the planned runs on CPU")
    check.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    for name, help_text in (
        ("run", "Train adapters, then predict and score the full matrix on CUDA"),
        ("train", "Train one adapter on CUDA"),
        ("predict", "Generate and score predictions for one variant on CUDA"),
    ):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        sub.add_argument("--model", required=name != "run", help="Model ID from the experiment config")
        sub.add_argument("--output", type=Path, help="Run directory (default runs/benchmark or runs/smoke)")
        sub.add_argument("--limit", type=positive_int, help="Use only the first N examples per split for a smoke run")
        if name == "train":
            sub.add_argument("--method", choices=TRAIN_METHODS, required=True)
        if name == "predict":
            sub.add_argument("--variant", required=True)

    args = parser.parse_args(argv)
    try:
        if args.command == "download":
            fetched = download(ROOT / "data")
            print(f"Downloaded {', '.join(fetched)}" if fetched else "All FinQA splits are already present and verified")
            return 0
        if args.command == "site":
            print(f"Wrote {len(build_site(ROOT / 'docs'))} files to {ROOT / 'docs'}")
            return 0
        if args.command in ("evaluate", "analyze"):
            score = evaluate_files if args.command == "evaluate" else analyze_files
            scores = score(args.predictions, args.gold, require_full=not args.allow_partial,
                           predicted_only=args.predicted_only,
                           legacy_character_spacing=args.legacy_character_spacing)
            if args.output:
                if args.output.resolve() in (args.predictions.resolve(), args.gold.resolve()):
                    raise ValueError("The score output must be separate from the predictions and gold files")
                write_json(args.output, scores)
            print(json.dumps(scores, indent=2))
            return 0

        config = load_config(args.config)
        if args.command == "plan":
            print(json.dumps(plan(config), indent=2))
            return 0

        selected = args.model
        if selected and selected not in config["models"]:
            parser.error(f"Unknown model {selected!r}. Choose from {', '.join(config['models'])}")
        choices = {variant.name: variant for variant in variants(config)}
        chosen = getattr(args, "variant", None)
        if chosen and chosen not in choices:
            parser.error(f"Unknown variant {chosen!r}. Choose from {', '.join(choices)}")
        output = args.output or ROOT / "runs" / ("smoke" if args.limit else "benchmark")
        run(args.command, config, [selected] if selected else list(config["models"]), output.resolve(), args.limit,
            method=getattr(args, "method", None), selected_variant=choices.get(chosen))
        return 0
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
