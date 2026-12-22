"""The instruction prompt template (Alpaca style).

Keeping this in one place means training and inference format prompts the exact
same way, which is what makes the fine-tuned model actually respond correctly.
"""


def build_prompt(instruction: str, input_text: str = "") -> str:
    instruction = (instruction or "").strip()
    if input_text and input_text.strip():
        return (
            f"### Instruction:\n{instruction}\n\n"
            f"### Input:\n{input_text.strip()}\n\n"
            f"### Response:\n"
        )
    return f"### Instruction:\n{instruction}\n\n### Response:\n"


def build_training_text(example: dict, eos_token: str = "") -> str:
    """Full prompt + target response, used to build training examples."""
    prompt = build_prompt(example["instruction"], example.get("input", ""))
    return prompt + example["output"].strip() + eos_token
