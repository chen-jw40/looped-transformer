#!/usr/bin/env python3
"""Evaluate an untouched Ouro checkpoint on TRACE with native vLLM inference."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams, __version__ as vllm_version

from ouro_pipeline.data import read_split, token_length_report
from ouro_pipeline.metrics import evaluate_task
from scripts.vllm_budget import gpu_budget

TASKS = ("FOMC", "ScienceQA", "NumGLUE-cm", "NumGLUE-ds", "C-STANCE", "MeetingBank", "Py150", "20Minuten")
MAX_NEW_TOKENS = {"FOMC": 8, "ScienceQA": 1024, "NumGLUE-cm": 32, "NumGLUE-ds": 32, "C-STANCE": 8, "MeetingBank": 1024, "Py150": 256, "20Minuten": 512}


def training_setup(path: Path) -> tuple[int, list[str]]:
    with path.open(encoding="utf-8") as handle:
        config = json.load(handle)["config"]
    loops, tasks = config["loops"], config["tasks"]
    if not isinstance(loops, int) or loops < 1 or config.get("eval_loops", loops) != loops:
        raise ValueError(f"{path}: invalid or inconsistent loop depth")
    if len(tasks) != len(TASKS) or set(tasks) != set(TASKS):
        raise ValueError(f"{path}: expected the eight TRACE tasks, got {tasks!r}")
    return loops, tasks


def save_summary(summary: dict, root: Path) -> None:
    temporary = root / ".summary.json.tmp"
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, root / "summary.json")


def encode_prompt(tokenizer, prompt: str, max_length: int, task: str) -> tuple[list[int], bool]:
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    available = max_length - 1
    truncated = len(ids) > available
    if truncated:
        ids = ids[-available:] if task == "Py150" else ids[:available]
    return [tokenizer.bos_token_id] + ids, truncated


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--training-summary", type=Path, default=Path("runs/trace_all_tasks_pilot_v2/summary.json"))
    parser.add_argument("--data-root", default="data/TRACE/TRACE-Benchmark/LLM-CL-Benchmark_5000")
    parser.add_argument("--tasks", nargs="+", choices=TASKS)
    parser.add_argument("--split", choices=("eval", "test"), default="test")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--loop-depth", type=int, help="Override the training loop depth for a depth ablation")
    parser.add_argument("--batch-size", type=int, help="Override automatic GPU-memory-based batch size")
    parser.add_argument("--gpu-memory-utilization", type=float)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.max_length < 2 or (args.batch_size is not None and args.batch_size < 1) or (args.limit is not None and args.limit < 1):
        parser.error("length must be >=2; batch size and limit must be positive")
    if args.loop_depth is not None and args.loop_depth < 1:
        parser.error("--loop-depth must be positive")
    if args.max_new_tokens is not None and args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if args.gpu_memory_utilization is not None and not 0 < args.gpu_memory_utilization <= 1:
        parser.error("--gpu-memory-utilization must be in (0, 1]")
    return args


def main() -> None:
    args = parse_args()
    training_loops, task_order = training_setup(args.training_summary)
    loops = args.loop_depth or training_loops
    tasks = args.tasks or task_order
    if args.output_dir.exists():
        raise FileExistsError(f"output directory already exists: {args.output_dir}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    largest_generation = max(args.max_new_tokens or MAX_NEW_TOKENS[task] for task in tasks)
    batch_size, utilization, free_gib, total_gib = gpu_budget(args.batch_size, args.gpu_memory_utilization)
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        trust_remote_code=True,
        hf_overrides={"total_ut_steps": loops},
        max_model_len=args.max_length + largest_generation,
        gpu_memory_utilization=utilization,
        max_num_seqs=batch_size,
        seed=args.seed,
    )

    root = args.output_dir
    root.mkdir(parents=True)
    summary = {
        "config": {**vars(args), "training_summary": str(args.training_summary), "output_dir": str(root), "tasks": tasks, "training_loop_depth": training_loops, "loop_depth": loops},
        "inference_engine": f"vLLM {vllm_version}, native OuroForCausalLM",
        "model_state": "untouched base model; no LoRA and no optimization",
        "evaluations": {"00_base_untrained": {}},
        "stage_status": {"00_base_untrained": {"evaluation": "running"}},
        "evaluation_runtime": {"batch_size": batch_size, "gpu_free_gib_at_start": free_gib,
                               "gpu_total_gib": total_gib, "gpu_memory_utilization": utilization},
    }
    save_summary(summary, root)

    for task in tasks:
        records = read_split(args.data_root, task, args.split)
        if args.limit is not None:
            records = records[:args.limit]
        report = token_length_report(records, tokenizer, args.max_length)
        predictions, references, sources = [], [], []
        truncated_count = 0
        path = root / "predictions" / "00_base_untrained" / f"{task}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        sampling = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens or MAX_NEW_TOKENS[task], detokenize=False)
        print(f"Evaluating {task}: split={args.split}, samples={len(records)}, K={loops}", flush=True)
        with path.open("w", encoding="utf-8") as handle:
            for offset in range(0, len(records), batch_size):
                chunk = records[offset:offset + batch_size]
                encoded = [encode_prompt(tokenizer, row["prompt"], args.max_length, task) for row in chunk]
                outputs = llm.generate([{"prompt_token_ids": ids} for ids, _ in encoded], sampling, use_tqdm=False)
                if len(outputs) != len(chunk):
                    raise RuntimeError(f"{task}: expected {len(chunk)} outputs, got {len(outputs)}")
                for index, (record, output, (_, truncated)) in enumerate(zip(chunk, outputs, encoded), start=offset):
                    prediction = tokenizer.decode(output.outputs[0].token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    predictions.append(prediction)
                    references.append(record["answer"])
                    sources.append(record["prompt"])
                    truncated_count += int(truncated)
                    handle.write(json.dumps({"index": index, "prompt": record["prompt"], "prediction": prediction, "reference": record["answer"], "prompt_truncated": truncated}, ensure_ascii=False) + "\n")
                handle.flush()
                print(f"{task}: {min(offset + len(chunk), len(records))}/{len(records)}", flush=True)

        metrics = evaluate_task(task, predictions, references, sources=sources)
        metrics.update({"prompt_overflow": 0, "truncated_prompts": truncated_count, "lengths": report, "prompt_truncation": "left" if task == "Py150" else "right", "eval_loops": loops})
        summary["evaluations"]["00_base_untrained"][task] = metrics
        save_summary(summary, root)

    summary["stage_status"]["00_base_untrained"]["evaluation"] = "complete"
    save_summary(summary, root)


if __name__ == "__main__":
    main()
