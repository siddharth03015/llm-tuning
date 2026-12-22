"""Load the instruction data and turn it into training tensors.

Only the response tokens contribute to the loss. The prompt tokens are masked
with -100 so the model learns to *produce* answers, not to copy the prompt.
`torch` is imported lazily so the pure helpers here stay importable without it.
"""
import json
import warnings
from typing import List, Dict
from .prompt import build_prompt, build_training_text


def load_jsonl(path: str) -> List[Dict]:
    """Load and validate a JSONL dataset of instruction/output examples."""
    rows: List[Dict] = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON ({exc.msg})") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected a JSON object")
            if not isinstance(row.get("instruction"), str) or not row["instruction"].strip():
                raise ValueError(f"{path}:{line_no}: missing or empty 'instruction'")
            if not isinstance(row.get("output"), str) or not row["output"].strip():
                raise ValueError(f"{path}:{line_no}: missing or empty 'output'")
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: dataset is empty")
    return rows


def pad_batch(batch: List[Dict], pad_token_id: int) -> Dict[str, List[List[int]]]:
    """Right-pad a batch of token/label sequences as plain Python lists."""
    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids, labels, attn = [], [], []
    for x in batch:
        seq_len = len(x["input_ids"])
        pad = max_len - seq_len
        input_ids.append(x["input_ids"] + [pad_token_id] * pad)
        labels.append(x["labels"] + [-100] * pad)
        attn.append([1] * seq_len + [0] * pad)
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attn,
    }


class CausalSFTDataset:
    """Builds input_ids and prompt-masked labels for each example."""

    def __init__(self, examples: List[Dict], tokenizer, max_len: int = 512):
        eos = getattr(tokenizer, "eos_token", None) or ""
        self.rows: List[Dict[str, List[int]]] = []
        skipped = 0

        for ex in examples:
            prompt = build_prompt(ex["instruction"], ex.get("input", ""))
            full = build_training_text(ex, eos_token=eos)

            input_ids = tokenizer(full, truncation=True, max_length=max_len)["input_ids"]
            prompt_ids = tokenizer(prompt, truncation=True, max_length=max_len)["input_ids"]
            prompt_len = min(len(prompt_ids), len(input_ids))

            if prompt_len >= len(input_ids):
                skipped += 1
                continue

            labels = [-100] * prompt_len + input_ids[prompt_len:]
            self.rows.append({"input_ids": input_ids, "labels": labels})

        if skipped:
            warnings.warn(
                f"Skipped {skipped} example(s) whose prompt filled max_len={max_len} "
                "leaving no response tokens to train on.",
                stacklevel=2,
            )
        if not self.rows:
            raise ValueError(
                f"No usable examples left after tokenization with max_len={max_len}. "
                "Increase --max-seq-len or shorten the prompts."
            )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> Dict:
        return self.rows[i]
