"""Shared protocol for unconstrained and depth-aware projected full fine-tuning."""
from __future__ import annotations

import json
import hashlib
import random
import shutil
import time
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ouro_pipeline.data import AnswerOnlyCollator, PromptAnswerDataset, fixed_subset, read_split
from ouro_pipeline.modeling import load_ouro, load_tokenizer, set_loop_count
from ouro_pipeline.projected_full import HistoricalFullWeightProjection, iter_full_linears
from ouro_pipeline.subspace import BasisStore, FullDepthActivationCollector
from ouro_pipeline.adaptive_subspace import AdaptiveBasisStore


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
        activations = collector.tensors()
    depths = range(args.loops) if depth is None else [depth]
    expected = {f"{key}@ut{d}" for key, _ in iter_full_linears(model, scope=args.projection_scope)
                for d in depths}
    missing = expected - activations.keys()
    if not expected or missing:
        raise RuntimeError(f"{task}: missing history activations: {sorted(missing)}")
    return activations, len(selected)


def run(args):
    projected = args.method == "projected"
    adaptive = projected and args.basis_strategy != "append"
    osft = args.method == "osft"
    olora = args.method == "olora"
    if args.output_dir.resolve().is_relative_to(Path("result").resolve()):
        raise ValueError("New training experiments must write to runs/, not result/")
    resuming = getattr(args, "resume", False)
    restored_summary, completed, model_path = None, 0, args.model
    if resuming:
        from scripts.training_resume import resume_plan
        restored_summary, completed, model_path = resume_plan(args)
        if completed == len(args.tasks):
            print("All training tasks are complete; continuing to evaluation", flush=True)
            return
    elif args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Full fine-tuning requires a CUDA GPU with BF16 autocast support")
    from ouro_pipeline.training import init_wandb, train_task, write_summary

    args.output_dir.mkdir(parents=True, exist_ok=resuming)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    run = init_wandb(args, args.output_dir)
    tokenizer = load_tokenizer(args.model)
    # FP32 master parameters keep the task-entry WU invariant numerically stable;
    # BF16 autocast handles the expensive forward and backward matrix products.
    model = load_ouro(model_path, args.loops, "cuda", dtype=torch.float32)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if not all(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("Full fine-tuning requires every model parameter to be trainable")
    olora_controller = None
    if olora:
        from ouro_pipeline.olora import ContinualOLoRA
        olora_controller = ContinualOLoRA(model, args.olora_rank, args.olora_alpha,
                                         args.olora_dropout, args.olora_orthogonality_weight,
                                         args.olora_norm_weight)
    bases = (AdaptiveBasisStore(args.history_rank, args.basis_strategy, args.basis_svd_method)
             if adaptive else BasisStore() if projected else None)
    summary = {
        "config": training_config(args),
        "method": ("O-LoRA with incremental frozen adapters and input-A overlap regularization" if olora else
                   "OSFT with task-stage weight-SVD budgets" if osft else
                   f"full fine-tuning with {args.basis_strategy} historical protection" if adaptive else
                   "full fine-tuning with final-depth activation projection" if projected and args.basis_depth_mode == "last" else
                   "full fine-tuning with all-depth activation projection" if projected and args.basis_depth_mode == "all" else
                   "full fine-tuning with task-depth activation projection" if projected else "unconstrained full fine-tuning"),
        "projection_scope": args.projection_scope if projected else None,
        "precision": "FP32 parameters and AdamW states; BF16 autocast; gradient checkpointing",
        "training": [], "stages": [], "evaluations": {},
        "evaluation_engine": "vLLM (Python experiment evaluate entry)",
        "wandb_run_id": run.id if run is not None else None,
        "training_status": "running",
    }
    if olora:
        from ouro_pipeline.olora import PAPER_URL, REFERENCE_URL, REFERENCE_COMMIT
        summary["olora_protocol"] = {
            "paper": PAPER_URL, "reference_code": REFERENCE_URL, "reference_commit": REFERENCE_COMMIT,
            "variant": "released code: input-side A, sum(abs(A_old @ A_new.T))",
            "norm_penalty": "sum of unsquared Frobenius norms of current A/B",
            "rank_per_task": args.olora_rank, "alpha": args.olora_alpha,
            "dropout": args.olora_dropout, "orthogonality_weight": args.olora_orthogonality_weight,
            "norm_weight": args.olora_norm_weight, "target_modules": ["q_proj", "v_proj"],
            "shared_across_loops": True, "base_and_historical_factors_frozen": True,
            "optimizer_reset_per_task": True, "replay": False,
            "validation_metric": "answer-token CE only, without regularization",
            "checkpoint_format": "dense cumulative weights plus separate historical adapter factors",
            "adaptation": "Ouro K=4/TRACE; lr=1e-5, batch=16, eval early stopping; differs from original training setup",
            "environment": {"torch": torch.__version__, "cuda": torch.version.cuda,
                            "gpu": torch.cuda.get_device_name()},
        }
    if osft:
        from ouro_pipeline.osft import StageOSFT, PAPER_URL, REFERENCE_URL, REFERENCE_COMMIT
        summary["osft_protocol"] = {
            "paper": PAPER_URL, "reference_code": REFERENCE_URL, "reference_commit": REFERENCE_COMMIT,
            "variant": "Appendix A.10 task-stage budget; local Ouro adaptation",
            "rank_schedule": "floor((stage - 1) / total_tasks * min(weight.shape))",
            "forward": "FP32 dense reconstruction; BF16 linear autocast",
            "svd_driver": "gesvd", "float32_matmul_precision": "highest; TF32 disabled for OSFT",
            "gradient_projection": True, "post_adamw_parameter_projection": True,
            "loop_depth_specific": False, "optimizer_reset_per_task": True,
            "checkpoint_format": "dense Ouro weights after restoring best eval-loss factors",
            "environment": {"torch": torch.__version__, "cuda": torch.version.cuda,
                            "gpu": torch.cuda.get_device_name()},
        }
    summary["data_sources"] = [{"task": task, "split": split,
                                "path": str((Path(args.data_root) / task / f"{split}.json").resolve()),
                                "sha256": hashlib.sha256((Path(args.data_root) / task / f"{split}.json").read_bytes()).hexdigest()}
                               for task in args.tasks for split in ("train", "eval", "test")]
    if resuming:
        if summary["data_sources"] != restored_summary.get("data_sources"):
            raise ValueError("Recovery data sources differ from the original experiment")
        backup = args.output_dir / f"summary.before_resume.{time.time_ns()}.json"
        shutil.copy2(args.output_dir / "summary.json", backup)
        summary = restored_summary
        summary["training_status"] = "running"
        summary.pop("training_error", None)
        summary.setdefault("recovery_history", []).append({
            "resumed_at": datetime.now(timezone.utc).isoformat(),
            "checkpoint": model_path, "completed_tasks": completed,
            "restart_task": args.tasks[completed], "summary_backup": str(backup),
            "mode": "task boundary; interrupted task restarted with a fresh AdamW",
            "rng": "original seed; per-task DataLoader generator; no global RNG checkpoint available",
        })
        print(f"Resuming full training after {completed} completed tasks from {model_path}; "
              f"restarting {args.tasks[completed]}", flush=True)
    if projected:
        summary["projection_protocol"] = {
            "basis_depth_mode": args.basis_depth_mode,
            "basis_axes": ["physical_linear_module", "loop_depth"],
            "history_update": "append residual directions; preserve existing basis",
            "basis_max_rank_per_bank": args.basis_max_rank,
            "stat_vectors_per_module_per_depth": args.stat_vectors_per_layer,
            "constraint": "W U = W_task_entry U; U is the orthogonal union of all stored depths",
            "basis_max_rank_per_module_per_depth": args.basis_max_rank,
            "scope": args.projection_scope,
        }
        if adaptive:
            summary["projection_protocol"] = {
                "basis_depth_mode": args.basis_depth_mode, "basis_strategy": args.basis_strategy,
                "basis_axes": ["physical_linear_module"],
                "history_axes": ["physical_linear_module", "loop_depth"],
                "history_update": "task-equal trace-normalized second moments; truncated spectral merge; reselect directions",
                "history_rank_per_depth": args.history_rank,
                "basis_max_rank_per_module": args.basis_max_rank,
                "svd_method": args.basis_svd_method, "depth_weights": "uniform over collected depths",
                "stat_vectors_per_module_per_depth": args.stat_vectors_per_layer,
                "constraint": "W Q = W_task_entry Q; Q fixed during each task",
                "scope": args.projection_scope,
            }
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
    write_summary(summary, args.output_dir)
    try:
        for stage, task in enumerate(args.tasks, 1):
            if stage <= completed:
                continue
            started = time.perf_counter()
            if osft or olora:
                torch.cuda.reset_peak_memory_stats()
            summary["current_training_stage"] = {"stage": stage, "task": task, "status": "running"}
            write_summary(summary, args.output_dir)
            route_depth = args.route_depths[stage - 1] if projected and args.basis_depth_mode == "task" else None
            if projected and args.basis_depth_mode == "last":
                route_depth = args.loops - 1
            source_depths = (list(range(args.loops)) if route_depth is None else [route_depth]) if projected else []
            set_loop_count(model, args.loops)
            if olora:
                olora_controller.begin_task(stage)
            controller = (HistoricalFullWeightProjection(
                model, {} if adaptive else bases.bases, scope=args.projection_scope,
                joint_bases=bases.bases if adaptive else None,
            ) if projected else None)
            if osft:
                controller = StageOSFT(model, stage, len(args.tasks), args.osft_tolerance)
            if projected and stage > 1 and not controller.constraints:
                raise RuntimeError(f"{task}: no historical full-weight constraints were built")
            records = read_split(args.data_root, task, "train")
            report = train_task(model, tokenizer, records, args, task, run, curves,
                                update_projection=controller, autocast_dtype=torch.bfloat16,
                                optimizer_step_offset=sum(item["optimizer_steps"] for item in summary["training"]),
                                regularizer=olora_controller)
            report.update({"stage": stage, "loop_depth": args.loops, "basis_source_depth": route_depth})
            if projected:
                report["basis_source_depths"] = source_depths
            if controller is not None:
                report["osft_diagnostics" if osft else "projection_diagnostics"] = controller.diagnostics()
                if osft:
                    controller.materialize()
                del controller
            if olora:
                report["olora_diagnostics"] = olora_controller.diagnostics()
                olora_controller.consolidate()
            if osft or olora:
                torch.cuda.synchronize()
                report.update(status="complete", stage_seconds=time.perf_counter() - started,
                              peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                              peak_reserved_bytes=torch.cuda.max_memory_reserved())
            summary["training"].append(report)
            checkpoint = f"{stage:02d}_after_{task}"
            checkpoint_path = args.output_dir / "checkpoints" / checkpoint
            checkpoint_path.mkdir(parents=True)
            with olora_controller.dense_export() if olora else nullcontext():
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
            if olora:
                adapter_path = args.output_dir / "adapters" / f"{checkpoint}.pt"
                adapter_path.parent.mkdir(exist_ok=True)
                torch.save(olora_controller.adapter_state(), adapter_path)
                stage_report["adapter_factors"] = str(adapter_path)
            if projected:
                # Randomized PCA must not perturb the next task's training RNG.
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    torch.manual_seed(args.seed + stage)
                    activations, sample_count = collect_history(model, tokenizer, records, args, task, route_depth)
                    sampled_vectors_by_depth = {key: value.shape[0] for key, value in activations.items()}
                    if adaptive:
                        updates = bases.update(activations, args.basis_max_rank,
                                               device=next(model.parameters()).device)
                    else:
                        updates = bases.update(activations, args.basis_max_rank, args.basis_residual_tolerance)
                basis_path = args.output_dir / "bases" / f"{checkpoint}.pt"
                bases.save(basis_path)
                stage_report.update({"basis_source_depth": route_depth, "basis_source_depths": source_depths,
                                     "basis": str(basis_path),
                                     "statistics_samples": sample_count, "basis_updates": updates,
                                     "sampled_vectors_by_depth": sampled_vectors_by_depth,
                                     "basis_storage_bytes": bases.storage_bytes()})
                if adaptive:
                    stage_report["basis_storage_breakdown"] = bases.storage_breakdown()
                del activations
            stage_report["evaluation"] = "pending"
            summary["stages"].append(stage_report)
            summary["current_training_stage"]["status"] = "complete"
            write_summary(summary, args.output_dir)
        summary["training_status"] = "complete"
        write_summary(summary, args.output_dir)
    except Exception as error:
        summary.update(training_status="failed", training_error=f"{type(error).__name__}: {error}")
        write_summary(summary, args.output_dir)
        raise
    finally:
        if run is not None:
            run.finish()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
