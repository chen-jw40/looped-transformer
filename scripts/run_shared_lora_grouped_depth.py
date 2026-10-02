#!/usr/bin/env python3
"""Fixed-budget shared LoRA with a configurable recurrent-depth schedule."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ouro_pipeline.data import AnswerOnlyCollator, PromptAnswerDataset, fixed_subset, read_split
from ouro_pipeline.modeling import add_shared_lora, load_ouro, load_tokenizer, set_loop_count
from ouro_pipeline.projected_lora import HistoricalUpdateProjection
from ouro_pipeline.subspace import BasisStore, DepthActivationCollector
from scripts.run_shared_lora import init_wandb, move, prompt_truncation, train_task, write_summary

TASKS = ["FOMC", "ScienceQA", "NumGLUE-cm", "NumGLUE-ds", "C-STANCE", "MeetingBank", "Py150", "20Minuten"]
DEPTHS = [1, 1, 2, 2, 3, 3, 4, 4]


@torch.inference_mode()
def collect(model, tokenizer, records, args, task, depth):
    selected = fixed_subset(records, args.stat_samples, args.seed)
    loader = DataLoader(PromptAnswerDataset(selected), batch_size=1, shuffle=False, collate_fn=AnswerOnlyCollator(tokenizer, args.max_length, prompt_truncation=prompt_truncation(args, task)))
    set_loop_count(model, depth); model.eval()
    with DepthActivationCollector(model, args.stat_vectors_per_layer, args.stat_vectors_per_call) as collector:
        for batch in loader:
            batch = move(batch, "cuda")
            model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=None, use_cache=False, exit_at_step=depth - 1, logits_to_keep=1)
    return collector.tensors(), selected


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--projection", choices=("none", "task-depth", "all-depths"), required=True); p.add_argument("--model", default="models/Ouro-1.4B"); p.add_argument("--data-root", default="data/TRACE/TRACE-Benchmark/LLM-CL-Benchmark_5000"); p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--depth-schedule", type=int, nargs=len(TASKS), default=[4]*len(TASKS), metavar="K")
    p.add_argument("--route-depths", type=int, nargs=len(TASKS), default=[0, 0, 1, 1, 2, 2, 3, 3], metavar="UT")
    p.add_argument("--train-limit", type=int, default=5000); p.add_argument("--eval-limit", type=int); p.add_argument("--eval-split", default="test"); p.add_argument("--eval-tasks", nargs="+", default=TASKS); p.add_argument("--eval-loops", type=int, default=1); p.add_argument("--eval-seen-only", action="store_true", default=True)
    p.add_argument("--rank", type=int, default=16); p.add_argument("--alpha", type=int, default=32); p.add_argument("--learning-rate", type=float, default=1e-4); p.add_argument("--weight-decay", type=float, default=0.0); p.add_argument("--micro-batch-size", type=int, default=1); p.add_argument("--gradient-accumulation", type=int, default=16); p.add_argument("--epochs", type=int, default=1); p.add_argument("--loops", type=int, default=1)
    p.add_argument("--max-length", type=int, default=4096); p.add_argument("--max-new-tokens", type=int); p.add_argument("--truncate-long-prompts", action="store_true", default=True); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--stat-samples", type=int, default=128); p.add_argument("--stat-vectors-per-call", type=int, default=8); p.add_argument("--stat-vectors-per-layer", type=int, default=2048); p.add_argument("--basis-max-rank", type=int, default=128); p.add_argument("--basis-residual-tolerance", type=float, default=0.05)
    p.add_argument("--projection-tolerance", type=float, default=1e-4)
    p.add_argument("--env-file", default=".env"); p.add_argument("--wandb-project", default="ouro-depth-projection"); p.add_argument("--wandb-entity"); p.add_argument("--wandb-run-name"); p.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    return p.parse_args()


def main():
    args = parse_args()
    if args.projection != "none":
        if not 0 < args.projection_tolerance < 1:
            raise ValueError("Projection tolerance must be between 0 and 1")
        if args.depth_schedule != [4]*len(TASKS):
            raise ValueError("Task-depth protection requires fixed K=4")
        invalid = [d for d, loops in zip(args.route_depths, args.depth_schedule) if d < 0 or d >= loops]
        if invalid: raise ValueError(f"Route depths must satisfy 0 <= UT < K: {invalid}")
    if args.output_dir.exists(): raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True)
    random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    run = init_wandb(args, args.output_dir); tokenizer = load_tokenizer(args.model)
    model = add_shared_lora(load_ouro(args.model, 4, "cuda"), args.rank, args.alpha)
    bases, curves = BasisStore(), {}
    summary = {"config": vars(args) | {"output_dir": str(args.output_dir), "tasks": TASKS}, "method": f"fixed-budget shared LoRA, projection={args.projection}", "training": [], "evaluations": {}, "stages": [], "evaluation_engine": "vLLM (run scripts/run_vllm_evaluations.py after training)", "wandb_run_id": run.id if run is not None else None}
    for stage, (task, depth, route_depth) in enumerate(zip(TASKS, args.depth_schedule, args.route_depths), 1):
        args.loops = depth; set_loop_count(model, depth)
        controller = (
            HistoricalUpdateProjection(
                model,
                bases.bases,
                depth=route_depth if args.projection == "task-depth" else None,
                tolerance=args.projection_tolerance,
            )
            if args.projection != "none" else None
        )
        records = read_split(args.data_root, task, "train")
        report = train_task(model, tokenizer, records, args, task, run, curves, update_projection=controller)
        report.update({"stage": stage, "loop_depth": depth})
        if controller is not None:
            report["projection_diagnostics"] = controller.diagnostics()
        summary["training"].append(report)
        activations, statistics = collect(model, tokenizer, records, args, task, depth)
        if args.projection == "task-depth":
            activations = {key: value for key, value in activations.items() if key.endswith(f"@ut{route_depth}")}
        updates = bases.update(activations, args.basis_max_rank, args.basis_residual_tolerance)
        checkpoint = f"{stage:02d}_after_{task}"
        adapter_path = args.output_dir / "checkpoints" / checkpoint; model.save_pretrained(adapter_path)
        basis_path = args.output_dir / "bases" / f"{checkpoint}.pt"; bases.save(basis_path)
        summary["stages"].append({"stage": stage, "task": task, "loop_depth": depth, "basis_source_depth": route_depth if args.projection == "task-depth" else None, "adapter": str(adapter_path), "basis": str(basis_path), "statistics_samples": len(statistics), "basis_updates": updates, "evaluation": "pending"})
        write_summary(summary, args.output_dir)
    if run is not None: run.finish()
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__": main()
