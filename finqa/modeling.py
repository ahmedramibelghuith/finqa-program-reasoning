"""Load the configured CUDA model, tokenizer, and optional adapter."""

import os
from pathlib import Path

from .prompts import stop_token_ids


def cuda_runtime(dtype_names: set[str]) -> dict:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("GPU runs require the CUDA PyTorch environment from requirements.txt") from error

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Training and model inference require an NVIDIA GPU.")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select one GPU with CUDA_VISIBLE_DEVICES for this experiment runner")
    device = torch.cuda.get_device_properties(0)
    if "bfloat16" in dtype_names and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError(f"{device.name} lacks native bfloat16 support required by the selected models")
    return {"gpu": device.name, "gpu_memory_mib": device.total_memory // (1024 ** 2), "cuda": torch.version.cuda}


def load_tokenizer(settings: dict):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(settings["pretrained"], revision=settings["revision"], use_fast=True)
    if not tokenizer.is_fast or not tokenizer.chat_template:
        raise ValueError(f"{settings['pretrained']} needs a fast tokenizer with a native chat template")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def load_base(settings: dict, quantization: dict | None = None):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    dtype = getattr(torch, settings["dtype"])
    options = {
        "revision": settings["revision"],
        "torch_dtype": dtype,
        "device_map": {"": 0},
        "low_cpu_mem_usage": True,
        "attn_implementation": "sdpa",
        "use_safetensors": True,
    }
    if quantization is not None:
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=quantization["quant_type"],
            bnb_4bit_use_double_quant=quantization["double_quant"],
            bnb_4bit_compute_dtype=dtype,
        )
    return AutoModelForCausalLM.from_pretrained(settings["pretrained"], **options)


def load_generator(settings: dict, generation: dict, adapter: Path | None, quantization: dict | None):
    import torch
    from transformers import GenerationConfig

    tokenizer = load_tokenizer(settings)
    model = load_base(settings, quantization)
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    if generation["max_context_tokens"] > model.config.max_position_embeddings:
        raise ValueError("generation.max_context_tokens exceeds the selected model's context limit")

    options = {key: value for key, value in generation.items() if key != "max_context_tokens"}
    generation_config = GenerationConfig(
        **options,
        eos_token_id=stop_token_ids(tokenizer),
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        use_cache=True,
    )

    def generate(input_ids: list[int]) -> str:
        device = model.get_input_embeddings().weight.device
        input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
        with torch.inference_mode():
            result = model.generate(
                input_ids=input_tensor,
                attention_mask=torch.ones_like(input_tensor),
                generation_config=generation_config,
            )
        return tokenizer.decode(result[0, len(input_ids):], skip_special_tokens=True).strip()

    return tokenizer, generate
