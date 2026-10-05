"""Shared protocol for unconstrained and task-depth projected full fine-tuning."""
from __future__ import annotations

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


from scripts.parameters import training_config

@torch.inference_mode()
def collect_history(model, tokenizer, records, args, task, depth):
    from ouro_pipeline.training import move, prompt_truncation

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


def run(args):
    projected = args.method == "projected"
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Full fine-tuning requires a CUDA GPU with BF16 autocast support")
    from ouro_pipeline.training import init_wandb, train_task, write_summary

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
        "config": training_config(args),
        "method": "full fine-tuning with task-depth activation projection" if projected else "unconstrained full fine-tuning",
        "projection_scope": args.projection_scope if projected else None,
        "precision": "FP32 parameters and AdamW states; BF16 autocast; gradient checkpointing",
        "training": [], "stages": [], "evaluations": {},
        "evaluation_engine": "vLLM (Python experiment evaluate entry)",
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
                model, bases.bases, scope=args.projection_scope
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
