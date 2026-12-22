"""Evaluate base vs fine-tuned LoRA adapter on a held-out JSONL file.

Computes token-weighted cross-entropy loss and perplexity on the response
tokens only (prompt tokens stay masked with -100, matching training).
`torch` is imported lazily so `compute_perplexity` stays pure Python.
"""
import math
from typing import Dict, Optional
from .config import Config, require_adapter_dir, resolve_base_model
from .dataset import load_jsonl, CausalSFTDataset, pad_batch
from .generate import generate_from_model


def compute_perplexity(loss: float) -> float:
    """Convert average cross-entropy loss to perplexity safely."""
    if math.isnan(loss):
        return float("nan")
    if math.isinf(loss) or loss > 700.0:
        return float("inf")
    return math.exp(loss)


def evaluate_dataset_loss(
    model,
    dataset: CausalSFTDataset,
    pad_token_id: int,
    batch_size: int = 1,
) -> float:
    """Token-weighted average cross-entropy loss over a CausalSFTDataset."""
    import torch

    device = next(model.parameters()).device
    total_loss = 0.0
    total_tokens = 0

    model.eval()
    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            batch = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
            padded = pad_batch(batch, pad_token_id)
            tensors = {k: torch.tensor(v, device=device) for k, v in padded.items()}

            outputs = model(**tensors)
            # In causal LM, label t is predicted by logit t-1, so ignore label[0].
            shifted_labels = tensors["labels"][:, 1:]
            num_tokens = int((shifted_labels != -100).sum().item())
            if num_tokens == 0:
                continue

            total_loss += float(outputs.loss.item()) * num_tokens
            total_tokens += num_tokens

    if total_tokens == 0:
        raise ValueError("Evaluation dataset had zero non-masked target tokens.")
    return total_loss / total_tokens


def evaluate(
    cfg: Config,
    base_model: Optional[str] = None,
    adapter_dir: Optional[str] = None,
    show_samples: int = 0,
    max_new_tokens: int = 128,
) -> Dict[str, float]:
    """Compare base model vs LoRA adapter on cfg.eval_file."""
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel

    adapter_path = adapter_dir or cfg.output_dir
    require_adapter_dir(adapter_path)
    resolved_base = base_model or resolve_base_model(adapter_path, cfg.base_model)

    examples = load_jsonl(cfg.eval_file)
    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    eval_ds = CausalSFTDataset(examples, tokenizer, cfg.max_seq_len)

    base = AutoModelForCausalLM.from_pretrained(resolved_base)
    model = PeftModel.from_pretrained(base, adapter_path)
    model.eval()

    with model.disable_adapter():
        base_loss = evaluate_dataset_loss(model, eval_ds, tokenizer.pad_token_id, cfg.batch_size)
    adapter_loss = evaluate_dataset_loss(model, eval_ds, tokenizer.pad_token_id, cfg.batch_size)

    base_ppl = compute_perplexity(base_loss)
    adapter_ppl = compute_perplexity(adapter_loss)
    delta = adapter_loss - base_loss

    print(f"Evaluated {len(eval_ds)} examples from '{cfg.eval_file}' (base: {resolved_base})")
    print(f"  Base model  -> loss: {base_loss:.4f} | perplexity: {base_ppl:.2f}")
    print(f"  LoRA model  -> loss: {adapter_loss:.4f} | perplexity: {adapter_ppl:.2f}")
    print(f"  Delta       -> loss: {delta:+.4f} ({'improved' if delta < 0 else 'worse/unchanged'})")

    if show_samples > 0:
        count = min(show_samples, len(examples))
        print(f"\n--- Sample comparisons ({count}) ---")
        for i in range(count):
            ex = examples[i]
            inp = ex.get("input", "")
            with model.disable_adapter():
                base_out = generate_from_model(
                    model, tokenizer, ex["instruction"], inp,
                    max_new_tokens=max_new_tokens, temperature=0.0,
                )
            adapter_out = generate_from_model(
                model, tokenizer, ex["instruction"], inp,
                max_new_tokens=max_new_tokens, temperature=0.0,
            )
            print(f"\n[{i + 1}] Instruction: {ex['instruction']}")
            if inp:
                print(f"    Input:     {inp}")
            print(f"    Reference: {ex['output'].strip()}")
            print(f"    Base:      {base_out}")
            print(f"    LoRA:      {adapter_out}")

    return {
        "base_loss": base_loss,
        "base_perplexity": base_ppl,
        "adapter_loss": adapter_loss,
        "adapter_perplexity": adapter_ppl,
        "loss_delta": delta,
        "num_examples": float(len(eval_ds)),
    }
