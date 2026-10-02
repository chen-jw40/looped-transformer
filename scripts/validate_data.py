#!/usr/bin/env python3
import argparse
import json

from ouro_pipeline.data import TASKS, read_split, token_length_report
from ouro_pipeline.modeling import load_tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--model", default="models/Ouro-1.4B")
    parser.add_argument("--tasks", nargs="+", default=list(TASKS))
    parser.add_argument("--max-length", type=int, default=1024)
    args = parser.parse_args()
    tokenizer = load_tokenizer(args.model)
    report = {}
    for task in args.tasks:
        report[task] = {}
        for split in ("train", "eval", "test"):
            records = read_split(args.data_root, task, split)
            report[task][split] = token_length_report(records, tokenizer, args.max_length)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

