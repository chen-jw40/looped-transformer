"""Offline joint full fine-tuning with the sequential per-task exposure budget."""
from __future__ import annotations

import hashlib
import json
import math
import random
import shutil
import time
from pathlib import Path

import torch

from ouro_pipeline.data import MixedAnswerOnlyCollator, fixed_subset, read_split, token_length_report
from ouro_pipeline.modeling import load_ouro, load_tokenizer
from ouro_pipeline import recovery
from scripts.parameters import REPO_ROOT, task_epochs, training_config


def prepare_mix(args):
    """Repeat each selected example exactly its task epoch count, then shuffle globally."""
    mixed, unique, sources = [], [], []
    for task in args.tasks:
        records = read_split(args.data_root, task, "train")
        indices = fixed_subset(list(range(len(records))), args.train_limit, args.seed)
        if not indices:
            raise ValueError(f"{task}: empty training split")
        selected = [{**records[index], "_task": task} for index in indices]
        epochs = task_epochs(args, task)
        unique.extend(selected)
        mixed.extend(selected * epochs)
        path = (Path(args.data_root) / task / "train.json").resolve()
        sources.append(dict(task=task, split="train", path=str(path),
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            source_samples=len(records), selected_indices=indices,
                            selected_samples=len(selected), epochs=epochs,
                            training_exposures=len(selected) * epochs))
    micro_steps = math.ceil(len(mixed) / args.micro_batch_size)
    protocol = dict(
        version="joint_exposure_v1", training_split="train", seed=args.seed,
        mixing="one global random permutation of all epoch-expanded training examples",
        optimizer="one AdamW instance for the entire mixture; no task resets",
        unique_training_samples=len(unique), training_exposures=len(mixed),
        micro_steps=micro_steps,
        optimizer_steps=math.ceil(micro_steps / args.gradient_accumulation),
        epochs_by_task={task: task_epochs(args, task) for task in args.tasks},
        prompt_truncation="Py150 left; other tasks right" if args.truncate_long_prompts else "error",
        evaluation="final checkpoint only; eval/test examples never enter the training mixture",
        comparison="sample exposures match sequential training; optimizer boundaries and reset schedule differ",
    )
    return mixed, unique, sources, protocol


def _validate_checkpoint(checkpoint):
    for name in ("config.json", "tokenizer_config.json", "modeling_ouro.py", "configuration_ouro.py"):
        if not (checkpoint / name).is_file():
            raise FileNotFoundError(checkpoint / name)
    index = checkpoint / "model.safetensors.index.json"
    shards = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
    for name in shards:
        if not (checkpoint / name).is_file() or not (checkpoint / name).stat().st_size:
            raise FileNotFoundError(checkpoint / name)


def run(args):
    from ouro_pipeline.training import init_wandb, train_task, write_summary

    if args.output_dir.resolve().is_relative_to((REPO_ROOT / "result").resolve()):
        raise ValueError("New training experiments must write to runs/, not result/")
    if args.method != "joint" or args.early_stopping or args.checkpoint_scope != "final":
        raise ValueError("Joint training requires method=joint, fixed exposure and final-only evaluation")
    resuming = getattr(args, "resume", False)
    if args.output_dir.exists() and not resuming:
        raise FileExistsError(args.output_dir)
    mixed, unique, sources, protocol = prepare_mix(args)
    for task in args.eval_tasks:
        path = (Path(args.data_root) / task / f"{args.eval_split}.json").resolve()
        sources.append(dict(task=task, split=args.eval_split, path=str(path),
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    config = training_config(args)
    checkpoint = args.output_dir / "checkpoints/joint_final"
    summary = dict(config=config, method="offline joint full fine-tuning (upper bound reference)",
                   precision="FP32 parameters and AdamW states; BF16 autocast; gradient checkpointing",
                   joint_protocol=protocol, data_sources=sources, training=[], stages=[],
                   evaluations={}, training_status="running")
    if resuming:
        summary = json.loads((args.output_dir / "summary.json").read_text())
        if (summary["config"] != config or summary["data_sources"] != sources
                or summary["joint_protocol"] != protocol):
            raise ValueError("Joint recovery must preserve the original configuration and data")
        if checkpoint.exists():
            _validate_checkpoint(checkpoint)
            if not summary["training"]:
                raise ValueError("Joint checkpoint has no committed training report")
            summary["training_status"] = "complete"
            summary.pop("training_error", None)
            write_summary(summary, args.output_dir)
            return
        if not recovery.enabled() or not recovery.checkpoint_path(args, "joint").is_file():
            raise ValueError("Joint resume requires OURO_RECOVERY_ENABLED=1 and a saved optimizer state")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Joint full fine-tuning requires a CUDA GPU with BF16 support")
    args.output_dir.mkdir(parents=True, exist_ok=resuming)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    summary.update(training_status="running", float32_matmul_precision="highest", tf32_allowed=False)
    summary.pop("training_error", None)
    write_summary(summary, args.output_dir)
    wandb_run = None
    try:
        wandb_run = init_wandb(args, args.output_dir)
        summary["wandb_run_id"] = wandb_run.id if wandb_run is not None else None
        tokenizer = load_tokenizer(args.model)
        model = load_ouro(args.model, args.loops, "cuda", dtype=torch.float32)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if not all(parameter.requires_grad for parameter in model.parameters()):
            raise RuntimeError("Joint full fine-tuning requires every parameter to be trainable")
        lengths = token_length_report(unique, tokenizer, args.max_length)
        started = time.perf_counter()
        report = train_task(
            model, tokenizer, mixed, args, "joint", wandb_run,
            autocast_dtype=torch.bfloat16, preselected=True, epochs_override=1,
            collator=MixedAnswerOnlyCollator(tokenizer, args.max_length,
                                            prompt_truncation="right" if args.truncate_long_prompts else "error"),
            length_report=lengths,
        )
        report.update(unique_samples=len(unique), training_exposures=len(mixed),
                      epochs_by_task=protocol["epochs_by_task"],
                      prompt_truncation=protocol["prompt_truncation"],
                      length_report_population="unique selected training examples",
                      status="complete",
                      elapsed_seconds=time.perf_counter() - started)
        summary["training"] = [report]
        summary["training_status"] = "exporting"
        write_summary(summary, args.output_dir)
        temporary = checkpoint.with_name("joint_final.pending")
        if temporary.exists():
            shutil.rmtree(temporary)
        temporary.mkdir(parents=True)
        model.save_pretrained(temporary, safe_serialization=True, max_shard_size="2GB")
        tokenizer.save_pretrained(temporary)
        for name in ("modeling_ouro.py", "configuration_ouro.py"):
            source = Path(args.model) / name
            if source.is_file() and not (temporary / name).is_file():
                shutil.copy2(source, temporary / name)
        _validate_checkpoint(temporary)
        temporary.rename(checkpoint)
        summary["stages"] = [dict(stage=len(args.tasks), task="joint", tasks=list(args.tasks),
                                  checkpoint="joint_final", evaluation="pending")]
        summary["training_status"] = "complete"
        write_summary(summary, args.output_dir)
        recovery.checkpoint_path(args, "joint").unlink(missing_ok=True)
    except Exception as error:
        summary.update(training_status="paused" if isinstance(error, recovery.TrainingPaused) else "failed",
                       training_error=f"{type(error).__name__}: {error}")
        write_summary(summary, args.output_dir)
        raise
    finally:
        if wandb_run is not None:
            wandb_run.finish()
