"""Load experiment settings and construct the default benchmark matrix."""

import re
from dataclasses import dataclass
from pathlib import Path

from .data import ROOT

DEFAULT_CONFIG = ROOT / "configs" / "experiments.yaml"
TRAIN_METHODS = ("lora", "qlora")


@dataclass(frozen=True)
class Variant:
    name: str
    adapter: str | None = None
    shots: int = 0
    retries: int = 0
    tool_turns: int = 0


def variants(config: dict) -> list[Variant]:
    icl = config["icl"]
    return [
        *(Variant(f"icl-{shots}shot", shots=shots) for shots in icl["shots"]),
        Variant("icl-executor", shots=icl["feedback_shots"], retries=icl["max_retries"]),
        Variant("lora", adapter="lora"),
        Variant("qlora", adapter="qlora"),
        Variant("lora-tool-calling", adapter="lora", tool_turns=config["tools"]["max_turns"]),
    ]


def split_path(config: dict, split: str) -> Path:
    return (ROOT / config["data"][split]).resolve()


def _keys(data, required: str, section: str, optional: str = "") -> None:
    required_keys = set(required.split())
    if not isinstance(data, dict):
        raise ValueError(f"{section} must be a YAML mapping")
    missing = required_keys - data.keys()
    unknown = data.keys() - (required_keys | set(optional.split()))
    if missing or unknown:
        raise ValueError(f"{section} has missing keys {sorted(missing)} and unknown keys {sorted(unknown)}")


def _integer(value, description: str, minimum: int = 1) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{description} must be an integer of at least {minimum}")


def load_config(path: Path) -> dict:
    import yaml

    with path.open(encoding="utf-8-sig") as file:
        config = yaml.safe_load(file)
    _keys(config, "seed data models training lora qlora generation icl tools", "config")
    _integer(config["seed"], "seed", 0)
    data = config["data"]
    _keys(data, "train validation test expected_test_examples", "data")
    if not all(isinstance(data[key], str) and data[key] for key in ("train", "validation", "test")):
        raise ValueError("Data split paths must be nonempty strings")
    _integer(data["expected_test_examples"], "data.expected_test_examples")

    models = config["models"]
    if not isinstance(models, dict) or not models:
        raise ValueError("models must map at least one model ID to its settings")
    for model, settings in models.items():
        if not isinstance(model, str) or not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", model):
            raise ValueError(f"Invalid model ID: {model!r}")
        _keys(settings, "pretrained revision dtype", f"models.{model}")
        if not all(isinstance(settings[key], str) and settings[key] for key in ("pretrained", "revision")):
            raise ValueError(f"models.{model} requires nonempty pretrained and revision strings")
        if settings["dtype"] not in ("bfloat16", "float16"):
            raise ValueError(f"models.{model}.dtype must be bfloat16 or float16")

    training = config["training"]
    integer_training = (
        "max_length num_train_epochs per_device_train_batch_size per_device_eval_batch_size "
        "gradient_accumulation_steps logging_steps save_total_limit"
    )
    _keys(training, integer_training + " gradient_checkpointing learning_rate weight_decay warmup_ratio "
          "lr_scheduler_type max_grad_norm", "training")
    for key in integer_training.split():
        _integer(training[key], f"training.{key}")
    if training["max_length"] % 8:
        raise ValueError("training.max_length must be a multiple of 8 for batch padding")

    lora = config["lora"]
    _keys(lora, "r lora_alpha lora_dropout target_modules", "lora")
    for key in ("r", "lora_alpha"):
        _integer(lora[key], f"lora.{key}")
    names = lora["target_modules"]
    if not isinstance(names, list) or not names or not all(isinstance(name, str) and name for name in names):
        raise ValueError("lora.target_modules must be a nonempty list of layer names")
    _keys(config["qlora"], "quant_type double_quant", "qlora")
    if config["qlora"]["quant_type"] not in ("nf4", "fp4"):
        raise ValueError("qlora.quant_type must be nf4 or fp4")

    generation = config["generation"]
    _keys(generation, "max_context_tokens max_new_tokens do_sample", "generation", "temperature top_p")
    _integer(generation["max_context_tokens"], "generation.max_context_tokens")
    _integer(generation["max_new_tokens"], "generation.max_new_tokens")
    budget = generation["max_context_tokens"] - generation["max_new_tokens"]
    if budget <= 0:
        raise ValueError("generation.max_context_tokens must exceed max_new_tokens")
    if not generation["do_sample"] and ("temperature" in generation or "top_p" in generation):
        raise ValueError("temperature and top_p require generation.do_sample: true")

    icl = config["icl"]
    _keys(icl, "shots selection example_tokens feedback_shots max_retries", "icl")
    shots = icl["shots"]
    if not isinstance(shots, list) or not shots:
        raise ValueError("icl.shots must be a nonempty list of shot counts")
    for count in shots:
        _integer(count, "icl.shots entry", 0)
    if len(set(shots)) != len(shots):
        raise ValueError("icl.shots must contain distinct shot counts")
    _integer(icl["feedback_shots"], "icl.feedback_shots", 0)
    _integer(icl["example_tokens"], "icl.example_tokens")
    _integer(icl["max_retries"], "icl.max_retries")
    if icl["selection"] not in ("diverse", "random"):
        raise ValueError("icl.selection must be diverse or random")
    if max(*shots, icl["feedback_shots"]) * icl["example_tokens"] >= budget:
        raise ValueError("The few-shot example budget must leave room for the test question")
    _keys(config["tools"], "max_turns", "tools")
    _integer(config["tools"]["max_turns"], "tools.max_turns")
    if config["tools"]["max_turns"] > 32:
        raise ValueError("tools.max_turns cannot exceed 32")
    for value, name in (
        (generation["do_sample"], "generation.do_sample"),
        (training["gradient_checkpointing"], "training.gradient_checkpointing"),
        (config["qlora"]["double_quant"], "qlora.double_quant"),
    ):
        if type(value) is not bool:
            raise ValueError(f"{name} must be true or false")
    return config
