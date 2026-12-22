"""Pure-python tests for the prompt template and data loading.
Run with: python -m unittest tests.test_prompt -v"""
import os
import unittest
from src.prompt import build_prompt, build_training_text
from src.dataset import load_jsonl


class TestPrompt(unittest.TestCase):
    def test_prompt_without_input(self):
        p = build_prompt("Say hello")
        self.assertIn("### Instruction:\nSay hello", p)
        self.assertTrue(p.endswith("### Response:\n"))
        self.assertNotIn("### Input:", p)

    def test_prompt_with_input(self):
        p = build_prompt("Summarise this", "some long text")
        self.assertIn("### Input:\nsome long text", p)
        self.assertTrue(p.endswith("### Response:\n"))

    def test_training_text_appends_output_and_eos(self):
        ex = {"instruction": "Say hi", "output": "hi there"}
        text = build_training_text(ex, eos_token="</s>")
        self.assertTrue(text.endswith("hi there</s>"))
        self.assertIn("### Response:\n", text)


class TestData(unittest.TestCase):
    def test_train_file_is_valid(self):
        path = os.path.join(os.path.dirname(__file__), "..", "data", "train.jsonl")
        rows = load_jsonl(path)
        self.assertGreaterEqual(len(rows), 10)
        for row in rows:
            self.assertIn("instruction", row)
            self.assertIn("output", row)
            self.assertTrue(row["output"].strip())


if __name__ == "__main__":
    unittest.main()
