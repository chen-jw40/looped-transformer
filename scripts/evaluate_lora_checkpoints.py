#!/usr/bin/env python3
"""Evaluate all PEFT checkpoints from a continual run with one vLLM engine."""
from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams, __version__ as vllm_version
from vllm.lora.request import LoRARequest

from ouro_pipeline.data import fixed_subset, read_split, token_length_report
from ouro_pipeline.metrics import evaluate_task
from scripts.evaluate_base import MAX_NEW_TOKENS, encode_prompt, save_summary
from scripts.vllm_budget import gpu_budget

PRIMARY_METRIC = {"FOMC": "accuracy", "ScienceQA": "accuracy", "NumGLUE-cm": "accuracy", "NumGLUE-ds": "accuracy", "C-STANCE": "accuracy", "MeetingBank": "rouge-L", "Py150": "similarity", "20Minuten": "rouge-L"}


def add_continual_metrics(summary: dict) -> None:
    tasks, evaluations = summary["config"]["tasks"], summary["evaluations"]
    matrix = {name: {task: {"metric": PRIMARY_METRIC[task], "value": result[PRIMARY_METRIC[task]]} for task, result in results.items()} for name, results in evaluations.items()}
    forgetting = {}
    names = list(matrix)
    for stage, task in enumerate(tasks, 1):
        learned = f"{stage:02d}_after_{task}"
        if task not in matrix.get(learned, {}):
            continue
        values = [matrix[name][task]["value"] for name in names[names.index(learned):] if task in matrix[name]]
        forgetting[task] = {"metric": PRIMARY_METRIC[task], "score_immediately_after_learning": values[0], "best_score_after_learning": max(values), "final_score": values[-1], "final_forgetting_from_best": max(values) - values[-1], "final_forgetting_from_acquisition": values[0] - values[-1]}
    normalized = lambda task, value: value / 100.0 if task == "Py150" else value
    averages = {name: (sum(normalized(task, value["value"]) for task, value in results.items()) / len(results) if results else None) for name, results in matrix.items()}
    final_name, final = names[-1], matrix[names[-1]]
    backward = [normalized(task, final[task]["value"]) - normalized(task, matrix[f"{stage:02d}_after_{task}"][task]["value"]) for stage, task in enumerate(tasks[:-1], 1) if task in matrix.get(f"{stage:02d}_after_{task}", {}) and task in final]
    forgetting_values = [normalized(task, value["final_forgetting_from_best"]) for task, value in forgetting.items()]
    summary["performance_matrix"], summary["forgetting"] = matrix, forgetting
    summary["continual_aggregates"] = {"normalization": "all metrics in [0,1]; Py150 fuzzy similarity divided by 100", "checkpoint_macro_average_available_tasks": averages, "final_checkpoint": final_name, "final_macro_average": averages[final_name], "backward_transfer": sum(backward) / len(backward) if backward else None, "backward_transfer_task_count": len(backward), "mean_final_forgetting_from_best": sum(forgetting_values) / len(forgetting_values) if forgetting_values else None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--checkpoints", nargs="+")
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, help="Override automatic GPU-memory-based batch size")
    parser.add_argument("--gpu-memory-utilization", type=float)
    args = parser.parse_args()
    if args.batch_size is not None and args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.gpu_memory_utilization is not None and not 0 < args.gpu_memory_utilization <= 1:
        parser.error("--gpu-memory-utilization must be in (0, 1]")

    with (args.run_dir / "summary.json").open(encoding="utf-8") as handle:
        source_summary = json.load(handle)
    summary = source_summary if args.output_dir in (None, args.run_dir) else deepcopy(source_summary)
    config = summary["config"]
    output = args.output_dir or args.run_dir
    output.mkdir(parents=True, exist_ok=True)
    checkpoints = args.checkpoints or [f"{stage:02d}_after_{task}" for stage, task in enumerate(config["tasks"], 1)]
    missing = [name for name in checkpoints if not (args.run_dir / "checkpoints" / name / "adapter_config.json").is_file()]
    if missing:
        raise FileNotFoundError(f"missing LoRA checkpoints: {missing}")
    loops = config["eval_loops"]
    max_length = config["max_length"]
    tokenizer = AutoTokenizer.from_pretrained(config["model"], trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    requested_tasks = args.tasks or config["eval_tasks"]
    largest_generation = max(config.get("max_new_tokens") or MAX_NEW_TOKENS[task] for task in requested_tasks)
    batch_size, utilization, free_gib, total_gib = gpu_budget(args.batch_size, args.gpu_memory_utilization)
    llm = LLM(model=config["model"], dtype="bfloat16", trust_remote_code=True, hf_overrides={"total_ut_steps": loops}, max_model_len=max_length + largest_generation, gpu_memory_utilization=utilization, max_num_seqs=batch_size, enable_lora=True, max_lora_rank=config["rank"], max_loras=1, max_cpu_loras=max(1, len(checkpoints)), seed=config["seed"])
    summary["evaluation_engine"] = f"vLLM {vllm_version}, native OuroForCausalLM with PEFT LoRA"
    summary["evaluation_runtime"] = {"batch_size": batch_size, "gpu_free_gib_at_start": free_gib,
                                     "gpu_total_gib": total_gib, "gpu_memory_utilization": utilization}

    for adapter_id, checkpoint in enumerate(checkpoints, 1):
        stage = 0 if checkpoint == "00_initial" else int(checkpoint.split("_", 1)[0])
        tasks = requested_tasks
        if config.get("eval_seen_only") and stage:
            tasks = [task for task in tasks if task in config["tasks"][:stage]]
        summary["evaluations"][checkpoint] = {}
        summary.setdefault("stage_status", {}).setdefault(checkpoint, {})["evaluation"] = "running"
        save_summary(summary, output)
        lora = LoRARequest(checkpoint, adapter_id, str(args.run_dir / "checkpoints" / checkpoint))
        for task in tasks:
            records = read_split(config["data_root"], task, config["eval_split"])
            records = fixed_subset(records, args.limit if args.limit is not None else config.get("eval_limit"), config["seed"])
            predictions, references, sources, truncations = [], [], [], 0
            path = output / "predictions" / checkpoint / f"{task}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            sampling = SamplingParams(temperature=0.0, max_tokens=config.get("max_new_tokens") or MAX_NEW_TOKENS[task], detokenize=False)
            with path.open("w", encoding="utf-8") as handle:
                for offset in range(0, len(records), batch_size):
                    chunk = records[offset:offset + batch_size]
                    encoded = [encode_prompt(tokenizer, row["prompt"], max_length, task) for row in chunk]
                    generated = llm.generate([{"prompt_token_ids": ids} for ids, _ in encoded], sampling, lora_request=lora, use_tqdm=False)
                    for index, (record, result, (_, truncated)) in enumerate(zip(chunk, generated, encoded), offset):
                        prediction = tokenizer.decode(result.outputs[0].token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                        predictions.append(prediction); references.append(record["answer"]); sources.append(record["prompt"]); truncations += int(truncated)
                        handle.write(json.dumps({"index": index, "prompt": record["prompt"], "prediction": prediction, "reference": record["answer"], "prompt_truncated": truncated}, ensure_ascii=False) + "\n")
            metrics = evaluate_task(task, predictions, references, sources=sources)
            metrics.update({"prompt_overflow": 0, "truncated_prompts": truncations, "lengths": token_length_report(records, tokenizer, max_length), "prompt_truncation": "left" if task == "Py150" else "right", "eval_loops": loops})
            summary["evaluations"][checkpoint][task] = metrics
            save_summary(summary, output)
        summary["stage_status"][checkpoint]["evaluation"] = "complete"
        save_summary(summary, output)
    add_continual_metrics(summary)
    save_summary(summary, output)


if __name__ == "__main__":
    main()
