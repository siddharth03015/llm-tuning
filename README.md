# llm-finetune-lab

![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

A small, readable lab for **instruction fine-tuning a language model with LoRA (or QLoRA)**. It takes a base model, trains lightweight LoRA adapters on instruction/response JSONL data, evaluates base vs fine-tuned loss and perplexity, saves or merges the adapter, and generates responses from the CLI. Everything is built directly on `transformers` + `peft`, so every step stays transparent instead of hidden behind a wrapper.

Defaults target **TinyLlama-1.1B** (runs on a free Colab GPU in a few minutes). For a quick CPU smoke test with no GPU, pass `--base-model distilgpt2`.

## What LoRA does

Full fine-tuning updates every weight in the model, which is slow and produces a full-size copy of the weights. **LoRA** (Low-Rank Adaptation) freezes the base weights and trains small low-rank matrices attached to attention projections. You train well under 1% of the parameters and store only a few megabytes for the adapter. At inference, the adapter is loaded on top of the frozen base model — or merged into it for standalone deployment.

## The pipeline

```text
instruction data (jsonl)
      │  format with Alpaca prompt template    (src/prompt.py)
      ▼
prompt + response text
      │  tokenize & mask prompt tokens (-100)  (src/dataset.py)
      ▼
input_ids + labels (loss only on the response)
      │  LoRA / QLoRA via peft + Trainer       (src/train.py)
      ▼
saved adapter  ──►  evaluate base vs LoRA      (src/evaluate.py)
               ──►  generate answers           (src/generate.py)
               ──►  merge into base weights    (src/merge.py)
```

During both training and evaluation, **prompt tokens are masked with `-100`** so the loss is computed only on response tokens. Examples whose prompt fills `max_seq_len` (leaving no response tokens) are skipped with a warning to prevent `NaN` loss.

## Installation

```bash
pip install -r requirements.txt
```

Core dependencies: `torch`, `transformers`, `peft`, `accelerate`, and `sentencepiece`.

For optional 4-bit QLoRA training on CUDA GPUs:

```bash
pip install bitsandbytes
```

## Quickstart

```bash
# 1. Fine-tune (TinyLlama-1.1B by default; use a GPU / Colab for a real run)
python cli.py train

# Optional: 4-bit QLoRA (requires CUDA + bitsandbytes)
python cli.py train --qlora

# Optional: quick CPU smoke test
python cli.py train --base-model distilgpt2 --epochs 1

# 2. Evaluate base vs fine-tuned loss and perplexity on data/eval.jsonl
python cli.py eval --show-samples 2

# 3. Generate with the trained adapter (base model auto-detected from adapter_config.json)
python cli.py generate "Explain what RAG is in one sentence."
python cli.py generate "Summarise this." --input "TinyLlama is a small 1.1B parameter language model."

# Greedy decoding (--temperature 0) or base-model comparison (--no-adapter)
python cli.py generate "Explain LoRA in one sentence." --temperature 0
python cli.py generate "Explain LoRA in one sentence." --no-adapter --base-model distilgpt2

# 4. Merge the adapter into base weights for standalone deployment
python cli.py merge --output-dir outputs/merged --dtype float16
```

## Prompt and data format

Training and evaluation data live in `data/train.jsonl` (12 examples) and `data/eval.jsonl` (4 examples). Each non-empty line must be a JSON object with non-empty `instruction` and `output` strings, plus an optional `input` string:

```json
{"instruction": "Explain LoRA in one sentence.", "input": "", "output": "LoRA trains small low-rank adapters while the base weights stay frozen."}
```

`src/prompt.py` formats every example with an Alpaca-style template:

```text
### Instruction:
<instruction>

### Input:          (included only when input is non-empty)
<input>

### Response:
<output><eos_token>
```

## CLI reference

### `train`

All fields from `src/config.py` can be overridden on the command line:

| Config field | CLI flag | Default | Meaning |
|---|---|---|---|
| `base_model` | `--base-model` | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | Base model to adapt |
| `train_file` | `--train-file` | `data/train.jsonl` | Training JSONL path |
| `eval_file` | `--eval-file` | `data/eval.jsonl` | Held-out eval JSONL path (evaluated each epoch if present) |
| `output_dir` | `--output-dir` | `outputs/adapter` | Directory to save the adapter and tokenizer |
| `max_seq_len` | `--max-seq-len` | `512` | Max tokens per example |
| `epochs` | `--epochs` | `3.0` | Number of training epochs |
| `batch_size` | `--batch-size` | `2` | Per-device train/eval batch size |
| `gradient_accumulation_steps` | `--grad-accum` | `1` | Gradient accumulation steps |
| `learning_rate` | `--learning-rate` | `2e-4` | Optimizer learning rate |
| `warmup_ratio` | `--warmup-ratio` | `0.0` | LR warmup fraction |
| `logging_steps` | `--logging-steps` | `5` | Logging interval |
| `seed` | `--seed` | `42` | Random seed |
| `lora_r` | `--lora-r` | `8` | LoRA rank |
| `lora_alpha` | `--lora-alpha` | `16` | LoRA scaling factor |
| `lora_dropout` | `--lora-dropout` | `0.05` | LoRA dropout probability |
| `target_modules` | `--target-modules` | auto | Comma-separated modules (`q_proj,v_proj` for LLaMA/Mistral/Qwen/Gemma/Phi/OPT, `c_attn` for GPT-2, `query_key_value` for Pythia/GPT-NeoX/Falcon/BLOOM) |
| `use_qlora` | `--qlora` | `False` | Enable 4-bit NF4 QLoRA training |

### `eval`

Compares base model vs LoRA adapter on response-token loss and perplexity using a single loaded base model (`disable_adapter()`).

| Flag | Default | Meaning |
|---|---|---|
| `--base-model` | auto from `adapter_config.json` | Override base model |
| `--adapter` | `outputs/adapter` | Saved PEFT adapter directory |
| `--eval-file` | `data/eval.jsonl` | Evaluation JSONL path |
| `--max-seq-len` | `512` | Max tokens per example |
| `--batch-size` | `2` | Evaluation batch size |
| `--show-samples` | `0` | Print N side-by-side reference/base/LoRA generations |
| `--max-new-tokens` | `128` | Max tokens per sample generation |

### `generate`

```bash
python cli.py generate "<instruction>" [options]
```

| Flag | Default | Meaning |
|---|---|---|
| `--input` | `""` | Optional input context |
| `--base-model` | auto from `adapter_config.json` | Override base model |
| `--adapter` | `outputs/adapter` | Saved PEFT adapter directory |
| `--max-new-tokens` | `200` | Maximum tokens to generate |
| `--temperature` | `0.7` | Sampling temperature (`0` for greedy decoding) |
| `--top-p` | `0.9` | Nucleus sampling probability |
| `--no-adapter` | `False` | Generate from the base model only |

### `merge`

Folds the LoRA adapter into the base weights and saves a standalone `safetensors` checkpoint and tokenizer.

| Flag | Default | Meaning |
|---|---|---|
| `--adapter` | `outputs/adapter` | Saved PEFT adapter directory |
| `--output-dir` | `outputs/merged` | Output directory for the merged model |
| `--base-model` | auto from `adapter_config.json` | Override base model |
| `--dtype` | model default | Optional precision (`float16`, `bfloat16`, `float32`) |

## Project structure

```text
llm-finetune-lab/
  .github/workflows/
    tests.yml         CI workflow running unittest discovery on Python 3.12
  cli.py              train / eval / generate / merge entry point
  src/
    __init__.py
    config.py         Config dataclass, target module defaults, adapter helpers
    prompt.py         Alpaca-style prompt and training text formatting
    dataset.py        JSONL loading/validation, prompt-masked dataset, padding
    train.py          LoRA / QLoRA setup, Trainer with eval loss, adapter saving
    evaluate.py       Token-weighted base vs LoRA loss, perplexity, sample compare
    generate.py       Auto-detected base + adapter inference
    merge.py          Merge LoRA weights into base model for deployment
  data/
    train.jsonl       12 instruction/response examples
    eval.jsonl        4 held-out evaluation examples
  tests/
    test_prompt.py    Prompt template and training data tests
    test_pipeline.py  Config, dataset masking, eval helpers, and CLI tests
  requirements.txt
  LICENSE
```

## Tests

The test suite runs purely on the Python standard library (no GPU, model download, or `torch` required):

```bash
python -m unittest discover -s tests -v
```

Currently includes 19 unit tests covering prompt formatting, config defaults and adapter resolution, JSONL validation, prompt masking and truncation guards, batch padding, perplexity computation, `transformers` `eval_strategy` compatibility, and CLI argument parsing across all four subcommands. CI runs the same command on push and pull requests via `.github/workflows/tests.yml`.

## Notes and limitations

- The bundled dataset is teaching-sized (12 train / 4 eval examples), so it demonstrates format and style adaptation rather than deep new knowledge. Swap in a larger JSONL dataset for real gains.
- CPU training works for `distilgpt2` but is slow for TinyLlama; use a GPU or Colab for the default model.
- QLoRA (`--qlora`) requires a CUDA-capable GPU and the optional `bitsandbytes` package.
- `generate`, `eval`, and `merge` auto-detect the base model from `adapter_config.json` and fail with an actionable error if the adapter directory is missing.

## License

MIT — Copyright (c) 2026 Siddharth Verma. See [LICENSE](LICENSE).
