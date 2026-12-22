"""Merge a trained LoRA adapter into the base model weights for standalone deployment."""
import os
from typing import Optional
from .config import Config, require_adapter_dir, resolve_base_model


_DTYPE_MAP = {
    "float16": "float16",
    "bfloat16": "bfloat16",
    "float32": "float32",
}


def merge_adapter(
    adapter_dir: str,
    output_dir: str,
    base_model: Optional[str] = None,
    dtype: Optional[str] = None,
) -> str:
    """Fold LoRA weights into the base model and save the merged checkpoint."""
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel

    require_adapter_dir(adapter_dir)
    resolved_base = base_model or resolve_base_model(adapter_dir, Config().base_model)

    load_kwargs = {}
    if dtype is not None:
        if dtype not in _DTYPE_MAP:
            raise ValueError(f"Unsupported dtype '{dtype}'. Choose from: {', '.join(_DTYPE_MAP)}.")
        load_kwargs["torch_dtype"] = getattr(torch, dtype)

    print(f"Loading base model '{resolved_base}' and adapter '{adapter_dir}'...")
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(resolved_base, **load_kwargs)
    model = PeftModel.from_pretrained(base, adapter_dir)

    merged = model.merge_and_unload()
    os.makedirs(output_dir, exist_ok=True)
    merged.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)
    print(f"Merged standalone model saved to '{output_dir}/'.")
    return output_dir
