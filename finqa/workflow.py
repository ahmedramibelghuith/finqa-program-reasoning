"""Run and resume the experiment matrix with comparable test artifacts."""

import hashlib
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .config import TRAIN_METHODS, Variant, split_path, variants
from .data import Example, load_examples, read_json, write_json
from .evaluate import evaluate
from .modeling import cuda_runtime
from .predict import predict_variant
from .prompts import valid_supervision
from .train import train_adapter


@dataclass
class Splits:
    train: list[Example]
    validation: list[Example]
    test: list[Example]


def load_splits(config: dict) -> Splits:
    examples = {name: load_examples(split_path(config, name)) for name in ("train", "validation", "test")}
    seen = set()
    for name, split in examples.items():
        if not split or any(not row.question for row in split):
            raise ValueError(f"The {name} split must contain examples with questions")
        ids = {row.id for row in split}
        if seen.intersection(ids):
            raise ValueError(f"The {name} split shares an example ID with another split")
        seen.update(ids)
    expected = config["data"]["expected_test_examples"]
    if len(examples["test"]) != expected:
        raise ValueError(f"Expected {expected} test examples, found {len(examples['test'])}")
    return Splits(**examples)


def plan(config: dict) -> dict:
    splits = load_splits(config)
    train, excluded_train = valid_supervision(splits.train)
    dev, excluded_dev = valid_supervision(splits.validation)
    return {
        "train_examples": len(splits.train), "training_targets": len(train), "excluded_train": excluded_train,
        "validation_examples": len(splits.validation), "validation_targets": len(dev), "excluded_validation": excluded_dev,
        "test_examples": len(splits.test),
        "models": list(config["models"]), "training_methods": list(TRAIN_METHODS),
        "evaluation_variants": [variant.name for variant in variants(config)],
    }


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _manifest(config: dict, limit: int | None, runtime: dict) -> dict:
    libraries = {}
    for package in ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "tokenizers"):
        try:
            libraries[package] = version(package)
        except PackageNotFoundError:
            libraries[package] = None
    return {
        "config": config, "sample_limit": limit, "runtime": runtime, "libraries": libraries,
        "data_sha256": {name: _digest(split_path(config, name)) for name in ("train", "validation", "test")},
        "code_sha256": {path.name: _digest(path) for path in sorted(Path(__file__).parent.glob("*.py"))},
    }


def _adapter_complete(path: Path) -> bool:
    return all((path / name).is_file() for name in (
        "training.json", "adapter/adapter_config.json", "adapter/adapter_model.safetensors",
    ))


def _train(config: dict, model: str, method: str, splits: Splits, output: Path, limit: int | None) -> None:
    location = output / model / "training" / method
    if _adapter_complete(location):
        print(f"Using completed {method} adapter for {model} in {location}", flush=True)
        return
    train_adapter(config, model, method, splits.train[:limit], splits.validation[:limit], location)


def _predict(config: dict, model: str, variant: Variant, splits: Splits, output: Path, limit: int | None) -> dict:
    location = output / model / "evaluation" / variant.name
    adapter = None
    if variant.adapter:
        training = output / model / "training" / variant.adapter
        if not _adapter_complete(training):
            raise ValueError(f"Missing completed {variant.adapter} training for {model} in {training}")
        adapter = training / "adapter"
    gold = splits.test[:limit]
    predictions = predict_variant(config, model, variant, splits.train, gold, location, adapter)
    metrics = evaluate(predictions, gold)
    write_json(location / "metrics.json", metrics)
    print(f"{model} {variant.name}: {metrics['execution_correct']}/{metrics['examples']} execution correct, "
          f"{metrics['program_exact_matches']}/{metrics['examples']} exact programs", flush=True)
    return {"model": model, "variant": variant.name, **metrics}


def run(
    command: str, config: dict, models: list[str], output: Path, limit: int | None,
    *, method: str | None = None, selected_variant: Variant | None = None,
) -> None:
    from filelock import FileLock, Timeout

    runtime = cuda_runtime({config["models"][model]["dtype"] for model in models})
    splits = load_splits(config)
    manifest = _manifest(config, limit, runtime)
    output.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(str(output / ".run.lock"), timeout=0):
            manifest_path = output / "run.json"
            if manifest_path.exists():
                if read_json(manifest_path) != manifest:
                    raise ValueError(f"Run inputs changed. Choose a new output directory instead of reusing {output}")
            else:
                write_json(manifest_path, manifest)
            if command == "train":
                _train(config, models[0], method, splits, output, limit)
            elif command == "predict":
                _predict(config, models[0], selected_variant, splits, output, limit)
            else:
                for model in models:
                    for train_method in TRAIN_METHODS:
                        _train(config, model, train_method, splits, output, limit)
                scores = [
                    _predict(config, model, variant, splits, output, limit)
                    for model in models for variant in variants(config)
                ]
                write_json(output / "summary.json", {"full_test": limit is None, "scores": scores})
    except Timeout as error:
        raise RuntimeError(f"Another process is using {output}") from error
