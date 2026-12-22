"""Command line entry point for the fine-tuning lab.

    python cli.py train
    python cli.py train --base-model distilgpt2 --epochs 1     # quick CPU smoke test
    python cli.py train --qlora                                # 4-bit QLoRA (CUDA + bitsandbytes)
    python cli.py eval --show-samples 2                        # compare base vs LoRA on eval.jsonl
    python cli.py generate "Explain what RAG is in one sentence."
    python cli.py merge --output-dir outputs/merged            # fold adapter into base weights
"""
import argparse
from typing import List, Optional
from src.config import Config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LoRA instruction fine-tuning lab.")
    sub = parser.add_subparsers(dest="command", required=True)

    # train
    t = sub.add_parser("train", help="Fine-tune the base model with LoRA or QLoRA")
    t.add_argument("--base-model", default=None)
    t.add_argument("--train-file", default=None)
    t.add_argument("--eval-file", default=None)
    t.add_argument("--output-dir", default=None)
    t.add_argument("--max-seq-len", type=int, default=None)
    t.add_argument("--epochs", type=float, default=None)
    t.add_argument("--batch-size", type=int, default=None)
    t.add_argument("--grad-accum", type=int, default=None, help="Gradient accumulation steps")
    t.add_argument("--learning-rate", type=float, default=None)
    t.add_argument("--warmup-ratio", type=float, default=None)
    t.add_argument("--logging-steps", type=int, default=None)
    t.add_argument("--seed", type=int, default=None)
    t.add_argument("--lora-r", type=int, default=None)
    t.add_argument("--lora-alpha", type=int, default=None)
    t.add_argument("--lora-dropout", type=float, default=None)
    t.add_argument(
        "--target-modules",
        default=None,
        help="Comma-separated module names to adapt (e.g. q_proj,v_proj)",
    )
    t.add_argument(
        "--qlora",
        action="store_true",
        help="Use 4-bit QLoRA (requires CUDA + bitsandbytes)",
    )

    # generate
    g = sub.add_parser("generate", help="Generate with the trained adapter")
    g.add_argument("instruction")
    g.add_argument("--input", default="")
    g.add_argument(
        "--base-model",
        default=None,
        help="Override base model (auto-detected from adapter_config.json by default)",
    )
    g.add_argument("--adapter", default=None, help="Path to the saved adapter dir")
    g.add_argument("--max-new-tokens", type=int, default=200)
    g.add_argument("--temperature", type=float, default=0.7, help="0 for greedy decoding")
    g.add_argument("--top-p", type=float, default=0.9)
    g.add_argument("--no-adapter", action="store_true", help="Generate from the base model only")

    # eval
    e = sub.add_parser("eval", help="Compare base vs fine-tuned model on eval.jsonl")
    e.add_argument("--base-model", default=None)
    e.add_argument("--adapter", default=None, help="Path to the saved adapter dir")
    e.add_argument("--eval-file", default=None)
    e.add_argument("--max-seq-len", type=int, default=None)
    e.add_argument("--batch-size", type=int, default=None)
    e.add_argument("--show-samples", type=int, default=0, help="Print N side-by-side generations")
    e.add_argument("--max-new-tokens", type=int, default=128)

    # merge
    m = sub.add_parser("merge", help="Merge the LoRA adapter into the base model weights")
    m.add_argument("--adapter", default=None, help="Path to the saved adapter dir")
    m.add_argument("--output-dir", default="outputs/merged", help="Where to save merged model")
    m.add_argument("--base-model", default=None)
    m.add_argument(
        "--dtype",
        choices=["float16", "bfloat16", "float32"],
        default=None,
        help="Optional precision when loading/saving the merged weights",
    )

    return parser


def apply_train_args(cfg: Config, args: argparse.Namespace) -> Config:
    """Apply parsed 'train' CLI arguments to a Config instance."""
    mapping = {
        "base_model": "base_model",
        "train_file": "train_file",
        "eval_file": "eval_file",
        "output_dir": "output_dir",
        "max_seq_len": "max_seq_len",
        "epochs": "epochs",
        "batch_size": "batch_size",
        "grad_accum": "gradient_accumulation_steps",
        "learning_rate": "learning_rate",
        "warmup_ratio": "warmup_ratio",
        "logging_steps": "logging_steps",
        "seed": "seed",
        "lora_r": "lora_r",
        "lora_alpha": "lora_alpha",
        "lora_dropout": "lora_dropout",
    }
    for arg_name, cfg_field in mapping.items():
        value = getattr(args, arg_name, None)
        if value is not None:
            setattr(cfg, cfg_field, value)

    if args.target_modules is not None:
        modules = [mod.strip() for mod in args.target_modules.split(",") if mod.strip()]
        if not modules:
            raise ValueError("--target-modules must contain at least one module name.")
        cfg.target_modules = modules

    if args.qlora:
        cfg.use_qlora = True

    return cfg


def main(argv: Optional[List[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = Config()

    if args.command == "train":
        from src.train import train

        apply_train_args(cfg, args)
        train(cfg)

    elif args.command == "generate":
        from src.generate import generate

        if args.adapter is not None:
            cfg.output_dir = args.adapter
        print(
            generate(
                cfg,
                args.instruction,
                input_text=args.input,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                base_model=args.base_model,
                use_adapter=not args.no_adapter,
            )
        )

    elif args.command == "eval":
        from src.evaluate import evaluate

        if args.adapter is not None:
            cfg.output_dir = args.adapter
        if args.eval_file is not None:
            cfg.eval_file = args.eval_file
        if args.max_seq_len is not None:
            cfg.max_seq_len = args.max_seq_len
        if args.batch_size is not None:
            cfg.batch_size = args.batch_size
        evaluate(
            cfg,
            base_model=args.base_model,
            adapter_dir=cfg.output_dir,
            show_samples=args.show_samples,
            max_new_tokens=args.max_new_tokens,
        )

    elif args.command == "merge":
        from src.merge import merge_adapter

        adapter_dir = args.adapter if args.adapter is not None else cfg.output_dir
        merge_adapter(
            adapter_dir=adapter_dir,
            output_dir=args.output_dir,
            base_model=args.base_model,
            dtype=args.dtype,
        )


if __name__ == "__main__":
    main()
