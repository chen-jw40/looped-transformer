#!/usr/bin/env python3
"""Run the baseline shared-LoRA sequence without replay or projection."""
from __future__ import annotations

import argparse
import json
import os
import random
import shlex
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from peft import PeftModel

from ouro_pipeline.data import AnswerOnlyCollator, PromptAnswerDataset, fixed_subset, read_split, token_length_report
from ouro_pipeline.modeling import add_shared_lora, final_exit_loss, load_ouro, load_tokenizer, set_loop_count


def move(batch, device):
    return {key: value.to(device) for key, value in batch.items()}


PRIMARY_METRIC = {
    "C-STANCE": "accuracy",
    "FOMC": "accuracy",
    "MeetingBank": "rouge-L",
    "Py150": "similarity",
    "ScienceQA": "accuracy",
    "NumGLUE-cm": "accuracy",
    "NumGLUE-ds": "accuracy",
    "20Minuten": "rouge-L",
}


def write_summary(summary, output_root):
    """Atomically persist progress so an interrupted evaluation is resumable."""
    path = output_root / "summary.json"
    temporary = output_root / ".summary.json.tmp"
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def prompt_truncation(args, task):
    if not args.truncate_long_prompts:
        return "error"
    return "left" if task == "Py150" else "right"


def load_env_file(path):
    """Load missing environment variables from a local dotenv-style file."""
    if not path.is_file():
        return
    unassigned_values = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        name, separator, value = line.partition("=")
        if separator and name.strip().isidentifier():
            value = value.strip()
            try:
                parsed = shlex.split(value, comments=True)
                value = parsed[0] if parsed else ""
            except ValueError:
                value = value.strip("\"'")
            os.environ.setdefault(name.strip(), value)
        elif not separator:
            unassigned_values.append(line)
    # Also accept a .env containing only the API key, with no variable name.
    if len(unassigned_values) == 1:
        os.environ.setdefault("WANDB_API_KEY", unassigned_values[0])


def init_wandb(args, output_root):
    load_env_file(Path(args.env_file))
    if args.wandb_mode == "disabled":
        return None
    if args.wandb_mode == "online" and not os.environ.get("WANDB_API_KEY"):
        raise RuntimeError("WANDB_MODE=online requested but WANDB_API_KEY is missing from environment/.env")
    import wandb

    return wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=args.wandb_run_name or output_root.name,
        dir=str(output_root),
        mode=args.wandb_mode,
        config={key: value for key, value in vars(args).items() if not key.startswith("wandb_") and key != "env_file"},
    )


def gpu_memory_metrics(device):
    """Return current GPU memory and the PyTorch peak since the last reset."""
    gib = 1024 ** 3
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    peak_reserved_bytes = torch.cuda.max_memory_reserved(device)
    return {
        "train/gpu/allocated_gib": torch.cuda.memory_allocated(device) / gib,
        "train/gpu/reserved_gib": torch.cuda.memory_reserved(device) / gib,
        "train/gpu/peak_allocated_gib": torch.cuda.max_memory_allocated(device) / gib,
        "train/gpu/peak_reserved_gib": peak_reserved_bytes / gib,
        "train/gpu/peak_reserved_pct": 100 * peak_reserved_bytes / total_bytes,
        # Device usage includes allocations from other processes on this GPU.
        "train/gpu/device_used_gib": (total_bytes - free_bytes) / gib,
        "train/gpu/device_total_gib": total_bytes / gib,
        "train/gpu/device_used_pct": 100 * (total_bytes - free_bytes) / total_bytes,
    }


def train_task(model, tokenizer, records, args, task, wandb_run=None, wandb_curves=None, update_projection=None, autocast_dtype=None, optimizer_step_offset=None):
    print(f"Training {task}: limit={args.train_limit}, epochs={args.epochs}", flush=True)
    set_loop_count(model, args.loops)
    selected = fixed_subset(records, args.train_limit, args.seed)
    report = token_length_report(selected, tokenizer, args.max_length)
    if report["over_max_length"] and not args.truncate_long_prompts:
        raise ValueError(f"{task}: {report['over_max_length']} training samples exceed max_length; report={report}")
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        PromptAnswerDataset(selected),
        batch_size=args.micro_batch_size,
        shuffle=True,
        generator=generator,
        collate_fn=AnswerOnlyCollator(
            tokenizer,
            args.max_length,
            prompt_truncation=prompt_truncation(args, task),
        ),
    )
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.learning_rate,
        weight_decay=getattr(args, "weight_decay", 0.0),
    )
    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses = []
    task_curve = []
    micro_steps = 0
    optimizer_steps = 0
    global_step = (optimizer_step_offset if optimizer_step_offset is not None
                   else wandb_run.step if wandb_run is not None else 0)
    accumulated = 0
    memory_device = torch.cuda.current_device() if wandb_run is not None else None
    if memory_device is not None:
        torch.cuda.reset_peak_memory_stats(memory_device)
    for _epoch in range(args.epochs):
        for batch_index, batch in enumerate(loader):
            batch = move(batch, "cuda")
            with torch.autocast(device_type="cuda", dtype=autocast_dtype or torch.bfloat16, enabled=autocast_dtype is not None):
                loss, _ = final_exit_loss(model, batch, args.loops)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{task}: non-finite loss at micro-step {micro_steps}")
            (loss / args.gradient_accumulation).backward()
            losses.append(loss.item())
            micro_steps += 1
            accumulated += 1
            is_boundary = accumulated == args.gradient_accumulation
            is_last = batch_index == len(loader) - 1
            if is_boundary or is_last:
                for name, parameter in model.named_parameters():
                    if parameter.requires_grad and parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                        raise FloatingPointError(f"{task}: non-finite gradient in {name}")
                optimizer.step()
                if update_projection is not None:
                    update_projection.after_step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1
                global_step += 1
                accumulated = 0
                if wandb_run is not None:
                    metrics = {
                        f"train/loss/{task}": loss.item(),
                        "train/optimizer_step": global_step,
                        **gpu_memory_metrics(memory_device),
                    }
                    if optimizer_step_offset is None:
                        wandb_run.log(metrics, step=global_step)
                    else:
                        # Evaluation and plot logs also advance W&B's internal step.
                        # The explicit metric remains the true optimizer-step count.
                        wandb_run.log(metrics)
                    torch.cuda.reset_peak_memory_stats(memory_device)
                    task_curve.append(loss.item())
                if optimizer_steps == 1 or optimizer_steps % 10 == 0:
                    print(f"{task}: optimizer_step={optimizer_steps} loss={loss.item():.6f}", flush=True)
    if wandb_run is not None:
        if wandb_curves is not None:
            wandb_curves[task] = task_curve
            import wandb
            wandb_run.log({
                "training/loss_curves": wandb.plot.line_series(
                    xs=[list(range(1, len(values) + 1)) for values in wandb_curves.values()],
                    ys=list(wandb_curves.values()),
                    keys=list(wandb_curves),
                    title="Training loss by dataset",
                    xname="Optimizer step within dataset",
                )
            })
    return {
        "task": task,
        "samples": len(selected),
        "micro_steps": micro_steps,
        "optimizer_steps": optimizer_steps,
        "first_loss": losses[0],
        "last_loss": losses[-1],
        "mean_loss": sum(losses) / len(losses),
        "lengths": report,
        "prompt_truncation": prompt_truncation(args, task),
    }


def continual_metrics(evaluations, tasks):
    checkpoint_names = list(evaluations)
    matrix = {}
    for checkpoint in checkpoint_names:
        matrix[checkpoint] = {}
        for task, result in evaluations[checkpoint].items():
            metric = PRIMARY_METRIC[task]
            matrix[checkpoint][task] = {"metric": metric, "value": result[metric]}

    forgetting = {}
    for stage, task in enumerate(tasks, start=1):
        learned_checkpoint = f"{stage:02d}_after_{task}"
        if learned_checkpoint not in matrix or task not in matrix[learned_checkpoint]:
            continue
        later = checkpoint_names[checkpoint_names.index(learned_checkpoint):]
        values = [matrix[name][task]["value"] for name in later if task in matrix[name]]
        final_value = values[-1]
        forgetting[task] = {
            "metric": PRIMARY_METRIC[task],
            "score_immediately_after_learning": values[0],
            "best_score_after_learning": max(values),
            "final_score": final_value,
            "final_forgetting_from_best": max(values) - final_value,
            "final_forgetting_from_acquisition": values[0] - final_value,
        }
    return matrix, forgetting


def continual_aggregates(matrix, forgetting, tasks):
    """Compute scale-normalized CL summaries while preserving native metrics."""
    def normalized(task, value):
        return value / 100.0 if task == "Py150" else value

    checkpoint_average = {}
    for checkpoint, results in matrix.items():
        values = [normalized(task, result["value"]) for task, result in results.items()]
        checkpoint_average[checkpoint] = sum(values) / len(values) if values else None

    final_checkpoint = list(matrix)[-1]
    final_results = matrix[final_checkpoint]
    backward_terms = []
    for stage, task in enumerate(tasks[:-1], start=1):
        acquisition = f"{stage:02d}_after_{task}"
        if task in matrix.get(acquisition, {}) and task in final_results:
            backward_terms.append(
                normalized(task, final_results[task]["value"])
                - normalized(task, matrix[acquisition][task]["value"])
            )
    forgetting_terms = [
        normalized(task, result["final_forgetting_from_best"])
        for task, result in forgetting.items()
    ]
    return {
        "normalization": "all metrics in [0,1]; Py150 fuzzy similarity divided by 100",
        "checkpoint_macro_average_available_tasks": checkpoint_average,
        "final_checkpoint": final_checkpoint,
        "final_macro_average": checkpoint_average[final_checkpoint],
        "backward_transfer": sum(backward_terms) / len(backward_terms) if backward_terms else None,
        "backward_transfer_task_count": len(backward_terms),
        "mean_final_forgetting_from_best": (
            sum(forgetting_terms) / len(forgetting_terms) if forgetting_terms else None
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/Ouro-1.4B")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", default="runs/fomc_scienceqa")
    parser.add_argument("--tasks", nargs="+", default=["FOMC", "ScienceQA"])
    parser.add_argument("--eval-tasks", nargs="+", default=["FOMC", "ScienceQA"])
    parser.add_argument("--eval-split", choices=["train", "eval", "test"], default="eval")
    parser.add_argument("--eval-limit", type=int)
    parser.add_argument(
        "--eval-seen-only",
        action="store_true",
        help="Evaluate only tasks learned by each saved checkpoint",
    )
    parser.add_argument("--loops", type=int, default=4)
    parser.add_argument("--eval-loops", type=int, default=4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--micro-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--train-limit", type=int, default=2000)
    parser.add_argument("--max-length", type=int, default=1152)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument(
        "--truncate-long-prompts",
        action="store_true",
        help="Explicitly truncate prompts to max_length while preserving complete answers",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-stage", type=int)
    parser.add_argument("--resume-checkpoint")
    parser.add_argument("--resume-summary")
    parser.add_argument("--env-file", default=".env", help="dotenv file used when WANDB_API_KEY is not exported")
    parser.add_argument("--wandb-project", default="ouro-training")
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-run-name")
    parser.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="online")
    args = parser.parse_args()
    if args.resume_stage is not None:
        if not args.resume_checkpoint or not args.resume_summary:
            parser.error("--resume-stage requires --resume-checkpoint and --resume-summary")
        if not 0 <= args.resume_stage <= len(args.tasks):
            parser.error("--resume-stage must identify an existing checkpoint stage")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA GPU with BF16 support is required")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    wandb_run = init_wandb(args, output_root)
    wandb_curves = {}
    tokenizer = load_tokenizer(args.model)
    base_model = load_ouro(args.model, args.loops, "cuda")
    if args.resume_stage is not None:
        model = PeftModel.from_pretrained(base_model, args.resume_checkpoint, is_trainable=True)
    else:
        model = add_shared_lora(base_model, args.rank, args.alpha)
    model.print_trainable_parameters()

    if args.resume_stage is not None:
        with Path(args.resume_summary).open(encoding="utf-8") as handle:
            summary = json.load(handle)
        configured_tasks = summary.get("config", {}).get("tasks")
        if configured_tasks != args.tasks:
            raise ValueError(
                f"Resume task order mismatch: summary has {configured_tasks}, command has {args.tasks}"
            )
        summary.setdefault("resume_history", []).append({
            "resume_stage": args.resume_stage,
            "resume_checkpoint": args.resume_checkpoint,
        })
        summary.setdefault("stage_status", {})
        write_summary(summary, output_root)
    else:
        summary = {
            "config": vars(args), "evaluations": {}, "training": [], "stage_status": {},
            "evaluation_engine": "vLLM (run scripts/run_vllm_evaluations.py after training)",
            "wandb_run_id": wandb_run.id if wandb_run is not None else None,
        }
        write_summary(summary, output_root)

    for stage, task in enumerate(args.tasks, start=1):
        if args.resume_stage is not None and stage <= args.resume_stage:
            continue
        records = read_split(args.data_root, task, "train")
        train_report = train_task(model, tokenizer, records, args, task, wandb_run, wandb_curves)
        train_report["stage"] = stage
        summary["training"].append(train_report)
        checkpoint_name = f"{stage:02d}_after_{task}"
        model.save_pretrained(output_root / "checkpoints" / checkpoint_name)
        summary["stage_status"][checkpoint_name] = {
            "training": "complete",
            "evaluation": "pending",
        }
        write_summary(summary, output_root)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
