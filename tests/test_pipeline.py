"""Pure-python tests for config, dataset masking, eval helpers, and CLI parsing.
Run with: python -m unittest discover -s tests -v"""
import json
import math
import os
import tempfile
import unittest
import warnings

import cli
from src.config import Config, default_target_modules, resolve_base_model, require_adapter_dir
from src.dataset import load_jsonl, pad_batch, CausalSFTDataset
from src.evaluate import compute_perplexity
from src.train import _eval_strategy_kwarg


class _CharTokenizer:
    """Minimal pure-python tokenizer stub (one token id per character)."""

    eos_token = "</s>"

    def __call__(self, text, truncation=False, max_length=None):
        ids = [ord(ch) for ch in text]
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return {"input_ids": ids}


class TestConfig(unittest.TestCase):
    def test_default_target_modules(self):
        self.assertEqual(default_target_modules("distilgpt2"), ["c_attn"])
        self.assertEqual(default_target_modules("gpt2-medium"), ["c_attn"])
        self.assertEqual(default_target_modules("EleutherAI/pythia-1b"), ["query_key_value"])
        self.assertEqual(default_target_modules("tiiuae/falcon-7b"), ["query_key_value"])
        self.assertEqual(default_target_modules("bigscience/bloom-560m"), ["query_key_value"])
        self.assertEqual(default_target_modules("TinyLlama/TinyLlama-1.1B-Chat-v1.0"), ["q_proj", "v_proj"])
        self.assertEqual(default_target_modules("mistralai/Mistral-7B-v0.1"), ["q_proj", "v_proj"])

    def test_resolve_base_model_reads_adapter_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = os.path.join(tmp, "adapter_config.json")
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump({"base_model_name_or_path": "distilgpt2"}, f)
            self.assertEqual(resolve_base_model(tmp, "fallback-model"), "distilgpt2")

    def test_resolve_base_model_falls_back_when_missing_or_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(resolve_base_model(tmp, "fallback-model"), "fallback-model")
            cfg_path = os.path.join(tmp, "adapter_config.json")
            with open(cfg_path, "w", encoding="utf-8") as f:
                f.write("{broken json")
            self.assertEqual(resolve_base_model(tmp, "fallback-model"), "fallback-model")

    def test_require_adapter_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = os.path.join(tmp, "does_not_exist")
            with self.assertRaises(FileNotFoundError):
                require_adapter_dir(missing)
            with self.assertRaises(FileNotFoundError):
                require_adapter_dir(tmp)
            with open(os.path.join(tmp, "adapter_config.json"), "w", encoding="utf-8") as f:
                json.dump({}, f)
            require_adapter_dir(tmp)


class TestDataset(unittest.TestCase):
    def test_eval_file_is_valid(self):
        path = os.path.join(os.path.dirname(__file__), "..", "data", "eval.jsonl")
        rows = load_jsonl(path)
        self.assertGreaterEqual(len(rows), 1)
        for row in rows:
            self.assertIn("instruction", row)
            self.assertIn("output", row)
            self.assertTrue(row["output"].strip())

    def test_load_jsonl_validation_errors(self):
        cases = [
            ("{not json}\n", "invalid JSON"),
            ('["not a dict"]\n', "JSON object"),
            ('{"instruction": "", "output": "ok"}\n', "instruction"),
            ('{"instruction": "hi", "output": "   "}\n', "output"),
            ("\n\n", "empty"),
        ]
        for content, expected in cases:
            with self.subTest(expected=expected):
                with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as f:
                    f.write(content)
                    path = f.name
                try:
                    with self.assertRaises(ValueError) as ctx:
                        load_jsonl(path)
                    self.assertIn(expected, str(ctx.exception))
                finally:
                    os.unlink(path)

    def test_prompt_tokens_are_masked(self):
        tok = _CharTokenizer()
        examples = [{"instruction": "Hi", "input": "", "output": "Bye"}]
        ds = CausalSFTDataset(examples, tok, max_len=256)
        self.assertEqual(len(ds), 1)
        row = ds[0]
        prompt = "### Instruction:\nHi\n\n### Response:\n"
        self.assertEqual(row["labels"][:len(prompt)], [-100] * len(prompt))
        expected_tail = [ord(ch) for ch in "Bye</s>"]
        self.assertEqual(row["labels"][len(prompt):], expected_tail)
        self.assertEqual(row["input_ids"][len(prompt):], expected_tail)

    def test_skips_fully_masked_truncated_example(self):
        tok = _CharTokenizer()
        examples = [
            {"instruction": "X" * 200, "output": "short"},
            {"instruction": "Hi", "output": "ok"},
        ]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ds = CausalSFTDataset(examples, tok, max_len=60)
        self.assertEqual(len(ds), 1)
        self.assertTrue(any("Skipped 1 example" in str(w.message) for w in caught))

    def test_raises_when_all_examples_truncated(self):
        tok = _CharTokenizer()
        examples = [{"instruction": "X" * 200, "output": "short"}]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with self.assertRaises(ValueError):
                CausalSFTDataset(examples, tok, max_len=20)

    def test_pad_batch(self):
        batch = [
            {"input_ids": [1, 2], "labels": [-100, 2]},
            {"input_ids": [3, 4, 5, 6], "labels": [-100, -100, 5, 6]},
        ]
        padded = pad_batch(batch, pad_token_id=9)
        self.assertEqual(padded["input_ids"], [[1, 2, 9, 9], [3, 4, 5, 6]])
        self.assertEqual(padded["labels"], [[-100, 2, -100, -100], [-100, -100, 5, 6]])
        self.assertEqual(padded["attention_mask"], [[1, 1, 0, 0], [1, 1, 1, 1]])


class TestHelpers(unittest.TestCase):
    def test_compute_perplexity(self):
        self.assertAlmostEqual(compute_perplexity(0.0), 1.0)
        self.assertAlmostEqual(compute_perplexity(math.log(4.0)), 4.0)
        self.assertTrue(math.isinf(compute_perplexity(1000.0)))
        self.assertTrue(math.isinf(compute_perplexity(float("inf"))))
        self.assertTrue(math.isnan(compute_perplexity(float("nan"))))

    def test_eval_strategy_kwarg_compat(self):
        class _NewArgs:
            def __init__(self, eval_strategy="no"):
                pass

        class _OldArgs:
            def __init__(self, evaluation_strategy="no"):
                pass

        self.assertEqual(_eval_strategy_kwarg(_NewArgs), "eval_strategy")
        self.assertEqual(_eval_strategy_kwarg(_OldArgs), "evaluation_strategy")


class TestCLI(unittest.TestCase):
    def test_train_overrides_all_fields(self):
        parser = cli.build_parser()
        args = parser.parse_args([
            "train",
            "--base-model", "distilgpt2",
            "--train-file", "custom_train.jsonl",
            "--eval-file", "custom_eval.jsonl",
            "--output-dir", "out/test",
            "--max-seq-len", "256",
            "--epochs", "0",
            "--batch-size", "4",
            "--grad-accum", "2",
            "--learning-rate", "1e-4",
            "--warmup-ratio", "0.1",
            "--logging-steps", "10",
            "--seed", "7",
            "--lora-r", "16",
            "--lora-alpha", "32",
            "--lora-dropout", "0.1",
            "--target-modules", "q_proj, k_proj ,v_proj",
            "--qlora",
        ])
        cfg = cli.apply_train_args(Config(), args)
        self.assertEqual(cfg.base_model, "distilgpt2")
        self.assertEqual(cfg.train_file, "custom_train.jsonl")
        self.assertEqual(cfg.eval_file, "custom_eval.jsonl")
        self.assertEqual(cfg.output_dir, "out/test")
        self.assertEqual(cfg.max_seq_len, 256)
        self.assertEqual(cfg.epochs, 0.0)
        self.assertEqual(cfg.batch_size, 4)
        self.assertEqual(cfg.gradient_accumulation_steps, 2)
        self.assertAlmostEqual(cfg.learning_rate, 1e-4)
        self.assertAlmostEqual(cfg.warmup_ratio, 0.1)
        self.assertEqual(cfg.logging_steps, 10)
        self.assertEqual(cfg.seed, 7)
        self.assertEqual(cfg.lora_r, 16)
        self.assertEqual(cfg.lora_alpha, 32)
        self.assertAlmostEqual(cfg.lora_dropout, 0.1)
        self.assertEqual(cfg.target_modules, ["q_proj", "k_proj", "v_proj"])
        self.assertTrue(cfg.use_qlora)

    def test_empty_target_modules_rejected(self):
        parser = cli.build_parser()
        args = parser.parse_args(["train", "--target-modules", " , "])
        with self.assertRaises(ValueError):
            cli.apply_train_args(Config(), args)

    def test_generate_eval_merge_subcommands_parse(self):
        parser = cli.build_parser()
        g = parser.parse_args([
            "generate", "Say hi", "--base-model", "distilgpt2",
            "--adapter", "out/a", "--temperature", "0", "--max-new-tokens", "64", "--no-adapter",
        ])
        self.assertEqual(g.command, "generate")
        self.assertEqual(g.base_model, "distilgpt2")
        self.assertEqual(g.temperature, 0.0)
        self.assertTrue(g.no_adapter)

        e = parser.parse_args(["eval", "--adapter", "out/a", "--show-samples", "2", "--batch-size", "4"])
        self.assertEqual(e.command, "eval")
        self.assertEqual(e.show_samples, 2)
        self.assertEqual(e.batch_size, 4)

        m = parser.parse_args(["merge", "--adapter", "out/a", "--output-dir", "out/m", "--dtype", "float16"])
        self.assertEqual(m.command, "merge")
        self.assertEqual(m.output_dir, "out/m")
        self.assertEqual(m.dtype, "float16")


if __name__ == "__main__":
    unittest.main()
