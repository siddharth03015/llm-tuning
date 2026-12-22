"""LoRA / QLoRA supervised fine-tuning with PEFT + transformers Trainer."""
import inspect
import os
from typing import Dict, Optional
from .config import Config, default_target_modules
from .dataset import load_jsonl, CausalSFTDataset, pad_batch
from .evaluate import compute_perplexity


def _make_collator(pad_token_id: int):
    import torch

    def collate(batch):
        padded = pad_batch(batch, pad_token_id)
        return {k: torch.tensor(v) for k, v in padded.items()}

    return collate


def _load_base_model(cfg: Config):
    import torch
    from transformers import AutoModelForCausalLM

    if cfg.use_qlora:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "QLoRA (4-bit training) requires a CUDA-capable GPU. "
                "Run without --qlora for CPU training."
            )
        try:
            from transformers import BitsAndBytesConfig
            from peft import prepare_model_for_kbit_training
        except ImportError as exc:
            raise RuntimeError(
                "QLoRA requires 'bitsandbytes'. Install it with: pip install bitsandbytes"
            ) from exc

        compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model = AutoModelForCausalLM.from_pretrained(
            cfg.base_model,
            quantization_config=bnb_config,
            device_map="auto",
        )
        model = prepare_model_for_kbit_training(model)
        return model

    return AutoModelForCausalLM.from_pretrained(cfg.base_model)


def _eval_strategy_kwarg(training_args_cls) -> str:
    """transformers 4.41 renamed evaluation_strategy to eval_strategy."""
    params = inspect.signature(training_args_cls.__init__).parameters
    return "eval_strategy" if "eval_strategy" in params else "evaluation_strategy"


def train(cfg: Config) -> Dict[str, float]:
    import torch
    from transformers import AutoTokenizer, TrainingArguments, Trainer
    from peft import LoraConfig, get_peft_model

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = _load_base_model(cfg)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False

    lora = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.target_modules or default_target_modules(cfg.base_model),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    train_ds = CausalSFTDataset(load_jsonl(cfg.train_file), tokenizer, cfg.max_seq_len)
    eval_ds: Optional[CausalSFTDataset] = None
    if cfg.eval_file and os.path.isfile(cfg.eval_file):
        eval_ds = CausalSFTDataset(load_jsonl(cfg.eval_file), tokenizer, cfg.max_seq_len)
        print(f"Training on {len(train_ds)} examples, evaluating on {len(eval_ds)} examples.")
    else:
        print(f"Training on {len(train_ds)} examples.")

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = torch.cuda.is_available() and not use_bf16

    strategy_key = _eval_strategy_kwarg(TrainingArguments)
    args_kwargs = {
        "output_dir": cfg.output_dir,
        "num_train_epochs": cfg.epochs,
        "per_device_train_batch_size": cfg.batch_size,
        "per_device_eval_batch_size": cfg.batch_size,
        "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
        "learning_rate": cfg.learning_rate,
        "warmup_ratio": cfg.warmup_ratio,
        "logging_steps": cfg.logging_steps,
        "seed": cfg.seed,
        "bf16": use_bf16,
        "fp16": use_fp16,
        "save_strategy": "no",
        "report_to": [],
        strategy_key: "epoch" if eval_ds is not None else "no",
    }
    args = TrainingArguments(**args_kwargs)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=_make_collator(tokenizer.pad_token_id),
    )
    train_result = trainer.train()
    metrics: Dict[str, float] = dict(train_result.metrics)

    if eval_ds is not None:
        eval_metrics = trainer.evaluate()
        metrics.update(eval_metrics)
        if "eval_loss" in eval_metrics:
            ppl = compute_perplexity(eval_metrics["eval_loss"])
            metrics["eval_perplexity"] = ppl
            print(f"Eval loss: {eval_metrics['eval_loss']:.4f} | Eval perplexity: {ppl:.2f}")

    os.makedirs(cfg.output_dir, exist_ok=True)
    model.save_pretrained(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)
    print(f"\nLoRA adapter saved to '{cfg.output_dir}/'.")
    return metrics
