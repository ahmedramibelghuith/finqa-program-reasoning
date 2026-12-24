"""Train a LoRA or QLoRA adapter with loss on the assistant turn."""

from pathlib import Path

from .data import Example, write_json
from .modeling import load_base, load_tokenizer
from .prompts import supervised_features, valid_supervision


def _features(tokenizer, examples: list[Example], max_length: int) -> tuple[list[dict], dict]:
    valid, excluded = valid_supervision(examples)
    features = []
    trimmed = 0
    for example, target in valid:
        row, was_trimmed = supervised_features(tokenizer, example, target, max_length)
        features.append(row)
        trimmed += was_trimmed
    if not features:
        raise ValueError("No valid supervised examples in the selected split")
    return features, {"examples": len(features), "context_trimmed": trimmed, "excluded": excluded}


def _last_checkpoint(output: Path) -> str | None:
    required = ("trainer_state.json", "adapter_model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth")
    complete = [
        path for path in output.glob("checkpoint-*")
        if path.name.removeprefix("checkpoint-").isdigit() and all((path / name).is_file() for name in required)
    ]
    if complete:
        return str(max(complete, key=lambda path: int(path.name.removeprefix("checkpoint-"))))
    return None


def train_adapter(
    config: dict, model_id: str, method: str, train: list[Example], dev: list[Example], output: Path,
) -> None:
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed

    settings = config["models"][model_id]
    options = dict(config["training"])
    max_length = options.pop("max_length")
    set_seed(config["seed"])
    tokenizer = load_tokenizer(settings)
    train_features, train_stats = _features(tokenizer, train, max_length)
    dev_features, dev_stats = _features(tokenizer, dev, max_length)
    print(f"{model_id} {method}: {len(train_features)} train / {len(dev_features)} validation examples", flush=True)

    quantized = method == "qlora"
    model = load_base(settings, config["qlora"] if quantized else None)
    if max_length > model.config.max_position_embeddings:
        raise ValueError("training.max_length exceeds the selected model's context limit")
    model.config.use_cache = False
    checkpointing = {"use_reentrant": False}
    if quantized:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=options["gradient_checkpointing"],
            gradient_checkpointing_kwargs=checkpointing,
        )
    model = get_peft_model(model, LoraConfig(**config["lora"], bias="none", task_type="CAUSAL_LM"))
    arguments = TrainingArguments(
        **options,
        output_dir=str(output),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        optim="paged_adamw_32bit" if quantized else "adamw_torch",
        bf16=settings["dtype"] == "bfloat16",
        fp16=settings["dtype"] == "float16",
        gradient_checkpointing_kwargs=checkpointing,
        prediction_loss_only=True,
        seed=config["seed"],
        data_seed=config["seed"],
        report_to="none",
        save_safetensors=True,
    )
    collator = DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100, pad_to_multiple_of=8)
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=train_features,
        eval_dataset=dev_features,
        processing_class=tokenizer,
        data_collator=collator,
    )
    result = trainer.train(resume_from_checkpoint=_last_checkpoint(output))
    trainer.save_model(str(output / "adapter"))
    write_json(output / "training.json", {
        "model": settings["pretrained"],
        "revision": model.config._commit_hash or settings["revision"],
        "method": method,
        "train": train_stats,
        "validation": dev_stats,
        "best_validation_loss": trainer.state.best_metric,
        "metrics": result.metrics,
    })
