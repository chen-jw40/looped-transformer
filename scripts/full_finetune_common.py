"""Shared protocol for unconstrained and task-depth projected full fine-tuning."""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ouro_pipeline.data import AnswerOnlyCollator, PromptAnswerDataset, fixed_subset, read_split
from ouro_pipeline.modeling import load_ouro, load_tokenizer, set_loop_count
from ouro_pipeline.projected_full import HistoricalFullWeightProjection, iter_full_linears
from ouro_pipeline.subspace import BasisStore, FullDepthActivationCollector


TASKS = ["FOMC", "ScienceQA", "NumGLUE-cm", "NumGLUE-ds", "C-STANCE", "MeetingBank", "Py150", "20Minuten"]
ROUTE_DEPTHS = [0, 0, 1, 1, 2, 2, 3, 3]


def parse_args(projected, argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="models/Ouro-1.4B")
    p.add_argument("--data-root", default="data/TRACE/TRACE-Benchmark/LLM-CL-Benchmark_5000")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--tasks", nargs="+", default=TASKS)
    p.add_argument("--eval-tasks", nargs="+", default=None)
    p.add_argument("--loops", type=int, default=4,
                   help="Number of physical recurrent passes during training (total_ut_steps)")
    p.add_argument("--eval-loops", type=int, default=4,
                   help="Number of physical recurrent passes during evaluation")
    p.add_argument("--train-limit", type=int, default=5000)
    p.add_argument("--eval-limit", type=int)
    p.add_argument("--eval-split", choices=("train", "eval", "test"), default="eval")
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--micro-batch-size", type=int, default=1)
    p.add_argument("--gradient-accumulation", type=int, default=16)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-length", type=int, default=4096)
    p.add_argument("--max-new-tokens", type=int)
    p.add_argument("--truncate-long-prompts", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--env-file", default=".env")
    p.add_argument("--wandb-project", default="ouro-full-finetune")
    p.add_argument("--wandb-entity")
    p.add_argument("--wandb-run-name")
    p.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="disabled")
    if projected:
        p.add_argument("--route-depths", type=int, nargs="+", default=None,
                       help="Zero-based activation sampling step per task; does not change the pass count")
        p.add_argument("--projection-scope", choices=("all-linear", "o-proj"), default="all-linear")
        p.add_argument("--projection-tolerance", type=float, default=1e-4)
        p.add_argument("--stat-samples", type=int, default=64)
        p.add_argument("--stat-vectors-per-call", type=int, default=4)
        p.add_argument("--stat-vectors-per-layer", type=int, default=256)
        p.add_argument("--basis-max-rank", type=int, default=128)
        p.add_argument("--basis-residual-tolerance", type=float, default=0.05)
    args = p.parse_args(argv)
    if args.eval_tasks is None:
        args.eval_tasks = list(args.tasks)
    if len(set(args.tasks)) != len(args.tasks) or any(task not in TASKS for task in args.tasks):
        p.error("--tasks must contain distinct supported TRACE tasks")
    if any(task not in args.tasks for task in args.eval_tasks):
        p.error("--eval-tasks must be a subset of --tasks")
    if any(value <= 0 for value in (args.loops, args.eval_loops, args.train_limit, args.micro_batch_size,
                                    args.gradient_accumulation, args.epochs, args.max_length)):
        p.error("Loop count, sample limits, batch sizes, epochs, and max length must be positive")
    if args.eval_limit is not None and args.eval_limit <= 0:
        p.error("--eval-limit must be positive")
    if args.learning_rate <= 0 or args.weight_decay < 0:
        p.error("Learning rate must be positive and weight decay nonnegative")
    if projected:
        if args.route_depths is None:
            args.route_depths = [ROUTE_DEPTHS[TASKS.index(task)] for task in args.tasks]
        if len(args.route_depths) != len(args.tasks):
            p.error("--route-depths needs one zero-based recurrent depth per task")
        if any(depth < 0 or depth >= args.loops for depth in args.route_depths):
            p.error("Every route depth must satisfy 0 <= depth < --loops")
        if not 0 < args.projection_tolerance < 1:
            p.error("--projection-tolerance must be between zero and one")
        if args.stat_samples <= 0 or args.stat_vectors_per_layer <= 0 or args.stat_vectors_per_call <= 0:
            p.error("Activation sampling counts must be positive")
        if args.basis_max_rank <= 0 or not 0 <= args.basis_residual_tolerance <= 1:
            p.error("Basis rank must be positive and residual tolerance in [0, 1]")
    return args


@torch.inference_mode()
def collect_history(model, tokenizer, records, args, task, depth):
    from scripts.run_shared_lora import move, prompt_truncation

    selected = fixed_subset(records, args.stat_samples, args.seed)
    loader = DataLoader(
        PromptAnswerDataset(selected), batch_size=1, shuffle=False,
        collate_fn=AnswerOnlyCollator(tokenizer, args.max_length,
                                     prompt_truncation=prompt_truncation(args, task)),
    )
    set_loop_count(model, args.loops)
    model.eval()
    with FullDepthActivationCollector(model, args.stat_vectors_per_layer,
                                      args.stat_vectors_per_call, args.projection_scope,
                                      target_depth=depth) as collector:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for batch in loader:
                batch = move(batch, "cuda")
                model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                      labels=None, use_cache=False, exit_at_step=args.loops - 1, logits_to_keep=1)
        return collector.tensors(), len(selected)


def main(projected, argv=None):
    args = parse_args(projected, argv)
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Full fine-tuning requires a CUDA GPU with BF16 autocast support")
    from scripts.run_shared_lora import init_wandb, train_task, write_summary

    args.output_dir.mkdir(parents=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    run = init_wandb(args, args.output_dir)
    tokenizer = load_tokenizer(args.model)
    # FP32 master parameters keep the task-entry WU invariant numerically stable;
    # BF16 autocast handles the expensive forward and backward matrix products.
    model = load_ouro(args.model, args.loops, "cuda", dtype=torch.float32)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if not all(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("Full fine-tuning requires every model parameter to be trainable")
    bases = BasisStore() if projected else None
    summary = {
        "config": vars(args) | {"output_dir": str(args.output_dir)},
        "method": "full fine-tuning with task-depth activation projection" if projected else "unconstrained full fine-tuning",
        "projection_scope": args.projection_scope if projected else None,
        "precision": "FP32 parameters and AdamW states; BF16 autocast; gradient checkpointing",
        "training": [], "stages": [], "evaluations": {},
        "evaluation_engine": "vLLM (run scripts/run_vllm_evaluations.py after training)",
        "wandb_run_id": run.id if run is not None else None,
    }
    if projected:
        projectable = {id(parameter)
                       for _, module in iter_full_linears(model, scope=args.projection_scope)
                       for parameter in (module.weight, module.bias) if parameter is not None}
        summary["projection_coverage"] = {
            "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
            "projectable_parameters": sum(parameter.numel() for parameter in model.parameters() if id(parameter) in projectable),
            "unprojected_parameter_names": [name for name, parameter in model.named_parameters()
                                            if parameter.requires_grad and id(parameter) not in projectable],
        }
    curves = {}
    try:
        for stage, task in enumerate(args.tasks, 1):
            route_depth = args.route_depths[stage - 1] if projected else None
            set_loop_count(model, args.loops)
            controller = (HistoricalFullWeightProjection(
                model, bases.bases, scope=args.projection_scope, tolerance=args.projection_tolerance
            ) if projected else None)
            if projected and stage > 1 and not controller.constraints:
                raise RuntimeError(f"{task}: no historical full-weight constraints were built")
            records = read_split(args.data_root, task, "train")
            report = train_task(model, tokenizer, records, args, task, run, curves,
                                update_projection=controller, autocast_dtype=torch.bfloat16,
                                optimizer_step_offset=sum(item["optimizer_steps"] for item in summary["training"]))
            report.update({"stage": stage, "loop_depth": args.loops, "basis_source_depth": route_depth})
            if controller is not None:
                report["projection_diagnostics"] = controller.diagnostics()
                del controller
            summary["training"].append(report)
            checkpoint = f"{stage:02d}_after_{task}"
            checkpoint_path = args.output_dir / "checkpoints" / checkpoint
            checkpoint_path.mkdir(parents=True)
            model.save_pretrained(checkpoint_path, safe_serialization=True, max_shard_size="2GB")
            tokenizer.save_pretrained(checkpoint_path)
            # vLLM loads each full checkpoint as a standalone trust_remote_code model.
            model_source = Path(args.model)
            if model_source.is_dir():
                for source_name in ("configuration_ouro.py", "modeling_ouro.py"):
                    source = model_source / source_name
                    if source.is_file() and not (checkpoint_path / source_name).is_file():
                        shutil.copy2(source, checkpoint_path / source_name)
            stage_report = {"stage": stage, "task": task, "loop_depth": args.loops,
                            "checkpoint": str(checkpoint_path)}
            if projected:
                # Randomized PCA must not perturb the next task's training RNG.
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    torch.manual_seed(args.seed + stage)
                    activations, sample_count = collect_history(model, tokenizer, records, args, task, route_depth)
                    if not activations:
                        raise RuntimeError(f"{task}: no activations collected at depth {route_depth}")
                    expected = {key for key, _ in iter_full_linears(model, scope=args.projection_scope)}
                    sampled = {key.rsplit("@ut", 1)[0] for key in activations}
                    missing = expected - sampled
                    if missing:
                        raise RuntimeError(f"{task}: missing activations at depth {route_depth}: {sorted(missing)}")
                    updates = bases.update(activations, args.basis_max_rank, args.basis_residual_tolerance)
                basis_path = args.output_dir / "bases" / f"{checkpoint}.pt"
                bases.save(basis_path)
                stage_report.update({"basis_source_depth": route_depth, "basis": str(basis_path),
                                     "statistics_samples": sample_count, "basis_updates": updates,
                                     "basis_storage_bytes": bases.storage_bytes()})
                del activations
            stage_report["evaluation"] = "pending"
            summary["stages"].append(stage_report)
            write_summary(summary, args.output_dir)
    finally:
        if run is not None:
            run.finish()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
