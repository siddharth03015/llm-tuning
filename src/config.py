"""Training configuration. Defaults are set for a small model so the pipeline
can be run end to end, and every field can be overridden from the CLI."""
import json
import os
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class Config:
    # Base model to fine-tune. TinyLlama runs on a free Colab GPU.
    # For a quick CPU smoke test, use: --base-model distilgpt2
    base_model: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

    train_file: str = "data/train.jsonl"
    eval_file: str = "data/eval.jsonl"
    output_dir: str = "outputs/adapter"

    max_seq_len: int = 512
    epochs: float = 3.0
    batch_size: int = 2
    gradient_accumulation_steps: int = 1
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.0
    logging_steps: int = 5
    seed: int = 42

    # LoRA hyper-parameters
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: Optional[List[str]] = None  # auto-picked if left as None

    # Optional 4-bit QLoRA (requires CUDA + bitsandbytes)
    use_qlora: bool = False


def default_target_modules(model_name: str) -> List[str]:
    """Which attention projections LoRA adapts, based on the model family."""
    name = model_name.lower()
    if "gpt2" in name:
        return ["c_attn"]
    if any(fam in name for fam in ("gpt-neox", "gpt_neox", "pythia", "bloom", "falcon")):
        return ["query_key_value"]
    # llama / tinyllama / mistral / qwen / gemma / phi / opt and most modern decoders
    return ["q_proj", "v_proj"]


def resolve_base_model(adapter_dir: str, fallback: str) -> str:
    """Read base_model_name_or_path from adapter_config.json when available."""
    cfg_path = os.path.join(adapter_dir, "adapter_config.json")
    if os.path.isfile(cfg_path):
        try:
            with open(cfg_path, encoding="utf-8") as f:
                data = json.load(f)
            base = data.get("base_model_name_or_path")
            if isinstance(base, str) and base.strip():
                return base.strip()
        except (OSError, json.JSONDecodeError):
            pass
    return fallback


def require_adapter_dir(adapter_dir: str) -> None:
    """Fail with an actionable message if no trained adapter exists yet."""
    if not os.path.isdir(adapter_dir):
        raise FileNotFoundError(
            f"Adapter directory '{adapter_dir}' not found. "
            "Run 'python cli.py train' first or pass --adapter <path>."
        )
    cfg_path = os.path.join(adapter_dir, "adapter_config.json")
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(
            f"No 'adapter_config.json' found in '{adapter_dir}'. "
            "Make sure the path points to a saved PEFT LoRA adapter directory."
        )
