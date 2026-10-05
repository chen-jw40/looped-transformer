"""Shared-LoRA training backend for the unified entry point."""
import json
import random
from pathlib import Path
import torch
from peft import PeftModel
from ouro_pipeline.data import read_split
from ouro_pipeline.modeling import add_shared_lora, load_ouro, load_tokenizer
from scripts.parameters import training_config
from ouro_pipeline.training import init_wandb, train_task, write_summary


def run(args):
    if args.output_dir.exists() and args.resume_stage is None:
        raise FileExistsError(args.output_dir)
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
            "config": training_config(args), "evaluations": {}, "training": [], "stage_status": {},
            "evaluation_engine": "vLLM (Python experiment evaluate entry)",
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
