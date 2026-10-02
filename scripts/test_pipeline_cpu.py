#!/usr/bin/env python3
import torch

from ouro_pipeline.data import AnswerOnlyCollator
from ouro_pipeline.metrics import evaluate_task


class TinyTokenizer:
    bos_token_id = 10
    eos_token_id = 0
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [ord(character) for character in text]


def main():
    tokenizer = TinyTokenizer()
    records = [
        {"prompt": "ab", "answer": "C"},
        {"prompt": "x", "answer": "D reason"},
    ]
    batch = AnswerOnlyCollator(tokenizer, max_length=32)(records)
    assert batch["input_ids"].shape == batch["labels"].shape
    expected_padding = batch["labels"].shape[1] - 5
    assert batch["labels"][0].tolist() == [-100, -100, -100, ord("C"), 0] + [-100] * expected_padding
    assert batch["attention_mask"][0].tolist() == [1] * 5 + [0] * expected_padding
    inference = AnswerOnlyCollator(tokenizer, max_length=32, inference=True)(records)
    assert "labels" not in inference
    assert inference["attention_mask"][1, 0].item() == 0
    fomc = evaluate_task("FOMC", ["A", "B extra", ""], ["A", "B", "C"])
    assert fomc["accuracy"] == 2 / 3
    scienceqa = evaluate_task("ScienceQA", ["\n B. answer\nreason", "bad"], ["B\nreason", "B\nwhy"])
    assert scienceqa["accuracy"] == 0.5
    assert scienceqa["format_failures"] == 1
    numglue = evaluate_task("NumGLUE-cm", ["The answer is 10.0", "result = 1,024"], ["10", "1024"])
    assert numglue["accuracy"] == 1.0
    try:
        AnswerOnlyCollator(tokenizer, max_length=2)([{"prompt": "abc", "answer": "D"}])
    except ValueError:
        pass
    else:
        raise AssertionError("Overlong sample was silently accepted")
    truncated = AnswerOnlyCollator(
        tokenizer,
        max_length=5,
        prompt_truncation="left",
    )([{"prompt": "abcd", "answer": "D"}])
    assert truncated["input_ids"][0].tolist() == [10, ord("c"), ord("d"), ord("D"), 0]
    zero_prompt_budget = AnswerOnlyCollator(
        tokenizer,
        max_length=3,
        prompt_truncation="left",
    )([{"prompt": "abcd", "answer": "D"}])
    assert zero_prompt_budget["input_ids"][0].tolist() == [10, ord("D"), 0]
    meeting = evaluate_task("MeetingBank", ["short summary"], ["short summary"])
    assert meeting["rouge-L"] > 0.99
    py150 = evaluate_task("Py150", ["x = <NUM_LIT>"], ["x = 0"])
    assert py150["similarity"] == 100
    simplification = evaluate_task(
        "20Minuten", ["A short sentence."], ["A short sentence."], sources=["A much longer sentence."]
    )
    assert 0 <= simplification["sari"] <= 100
    assert torch.all(batch["labels"][batch["attention_mask"] == 0] == -100)
    print("CPU pipeline tests passed")


if __name__ == "__main__":
    main()
