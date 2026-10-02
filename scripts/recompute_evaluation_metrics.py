#!/usr/bin/env python3
"""Recompute metrics from saved prediction JSONL files without model inference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ouro_pipeline.metrics import evaluate_task
from scripts.evaluate_base import save_summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+", type=Path)
    args = parser.parse_args()
    for root in args.run_dirs:
        with (root / "summary.json").open(encoding="utf-8") as handle:
            summary = json.load(handle)
        for checkpoint, old_results in summary["evaluations"].items():
            for task, old in old_results.items():
                path = root / "predictions" / checkpoint / f"{task}.jsonl"
                with path.open(encoding="utf-8") as handle:
                    rows = [json.loads(line) for line in handle]
                metrics = evaluate_task(
                    task,
                    [row["prediction"] for row in rows],
                    [row["reference"] for row in rows],
                    sources=[row["prompt"] for row in rows],
                )
                for key in ("prompt_overflow", "truncated_prompts", "lengths", "prompt_truncation", "eval_loops"):
                    if key in old:
                        metrics[key] = old[key]
                old_results[task] = metrics
        summary["metrics_recomputed_from_predictions"] = True
        save_summary(summary, root)
        print(f"Recomputed {root}", flush=True)


if __name__ == "__main__":
    main()
