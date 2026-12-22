"""Load the base model plus the trained LoRA adapter and generate a response."""
from typing import Optional
from .config import Config, require_adapter_dir, resolve_base_model
from .prompt import build_prompt


def generate_from_model(
    model,
    tokenizer,
    instruction: str,
    input_text: str = "",
    max_new_tokens: int = 200,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> str:
    """Generate a response using an already-loaded model and tokenizer."""
    import torch

    prompt = build_prompt(instruction, input_text)
    inputs = tokenizer(prompt, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if temperature is not None and temperature > 0:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p
    else:
        gen_kwargs["do_sample"] = False

    with torch.no_grad():
        output = model.generate(**inputs, **gen_kwargs)

    generated = output[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def generate(
    cfg: Config,
    instruction: str,
    input_text: str = "",
    max_new_tokens: int = 200,
    temperature: float = 0.7,
    top_p: float = 0.9,
    base_model: Optional[str] = None,
    use_adapter: bool = True,
) -> str:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel

    if use_adapter:
        require_adapter_dir(cfg.output_dir)
        resolved_base = base_model or resolve_base_model(cfg.output_dir, cfg.base_model)
        tokenizer = AutoTokenizer.from_pretrained(cfg.output_dir)
        base = AutoModelForCausalLM.from_pretrained(resolved_base)
        model = PeftModel.from_pretrained(base, cfg.output_dir)
    else:
        resolved_base = base_model or cfg.base_model
        tokenizer = AutoTokenizer.from_pretrained(resolved_base)
        model = AutoModelForCausalLM.from_pretrained(resolved_base)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.eval()
    return generate_from_model(
        model,
        tokenizer,
        instruction,
        input_text=input_text,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
    )
