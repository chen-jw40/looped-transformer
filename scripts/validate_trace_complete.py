#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


VARIANTS = (
    "LLM-CL-Benchmark_500",
    "LLM-CL-Benchmark_1000",
    "LLM-CL-Benchmark_5000",
    "LLM-CL-Benchmark_Reasoning",
)
TASKS = (
    "C-STANCE",
    "FOMC",
    "MeetingBank",
    "Py150",
    "ScienceQA",
    "NumGLUE-cm",
    "NumGLUE-ds",
    "20Minuten",
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/TRACE/TRACE-Benchmark")
    args = parser.parse_args()
    root = Path(args.root)
    report = {"root": str(root), "variants": {}}
    for variant in VARIANTS:
        report["variants"][variant] = {}
        for task in TASKS:
            split_counts = {}
            for split in ("train", "eval", "test"):
                path = root / variant / task / f"{split}.json"
                if not path.is_file():
                    raise FileNotFoundError(path)
                with path.open(encoding="utf-8") as handle:
                    records = json.load(handle)
                for index, record in enumerate(records):
                    if not isinstance(record.get("prompt"), str) or not isinstance(record.get("answer"), str):
                        raise ValueError(f"{path}: invalid item {index}")
                split_counts[split] = len(records)
            report["variants"][variant][task] = split_counts
    lima = {}
    for variant in VARIANTS[:3]:
        lima[variant] = {}
        for split in ("train", "eval", "test"):
            path = root / variant / "Lima" / f"{split}.json"
            if not path.is_file():
                raise FileNotFoundError(path)
            with path.open(encoding="utf-8") as handle:
                lima[variant][split] = len(json.load(handle))
    report["replay_dataset_Lima"] = lima
    report["complete"] = True
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

