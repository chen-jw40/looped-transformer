"""Single parameter registry for every training and evaluation entry point."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TASKS = ["FOMC", "ScienceQA", "NumGLUE-cm", "NumGLUE-ds", "C-STANCE", "MeetingBank", "Py150", "20Minuten"]
ROUTE_DEPTHS = [0, 0, 1, 1, 2, 2, 3, 3]
MAX_NEW_TOKENS = {"FOMC": 8, "ScienceQA": 1024, "NumGLUE-cm": 32, "NumGLUE-ds": 32,
                  "C-STANCE": 8, "MeetingBank": 1024, "Py150": 256, "20Minuten": 512}
PRIMARY_METRICS = {task: "similarity" if task == "Py150" else "sari" if task == "20Minuten"
                   else "rouge-L" if task == "MeetingBank" else "accuracy" for task in TASKS}
MODEL = "models/Ouro-1.4B"
DATA_ROOT = "data/TRACE/TRACE-Benchmark/LLM-CL-Benchmark_5000"
TEST_LOOPS = 4
TEST_MAX_LENGTH = 4096
TEST_TEMPERATURE = 0.0
FINAL_CHECKPOINT = f"{len(TASKS):02d}_after_{TASKS[-1]}"
TEST_OUTPUT = Path("runs/20261005_direct_finetune_k4_5seeds_test")
TEST_SOURCES = {42: "runs/20261002_full_unconstrained_k4_vllm",
                **{seed: f"runs/20261004_full_unconstrained_k4_seeds/seed{seed}" for seed in range(43, 47)}}


def inference_options(parser):
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)


def training_config(args):
    config = {key: value for key, value in vars(args).items()
              if key not in {"command", "dry_run", "train_only"}}
    config["output_dir"] = str(args.output_dir)
    config["primary_metrics"] = PRIMARY_METRICS
    if args.method != "grouped":
        config.pop("depth_schedule", None)
    return config


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Unified eight-task Ouro experiments (PBS + Python)")
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train", help="Train with eval early stopping, then score on test")
    train.add_argument("--method", choices=("full", "projected", "lora", "grouped"), default="full")
    train.add_argument("--output-dir", type=Path, required=True)
    train.add_argument("--model", default=MODEL)
    train.add_argument("--data-root", default=DATA_ROOT)
    train.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    train.add_argument("--eval-tasks", nargs="+", choices=TASKS)
    train.add_argument("--loops", type=int, default=4)
    train.add_argument("--eval-loops", type=int)
    train.add_argument("--train-limit", type=int, default=5000)
    train.add_argument("--eval-limit", type=int)
    train.add_argument("--eval-split", choices=("eval", "test"), default="test")
    train.add_argument("--checkpoint-scope", choices=("final", "all"), default="final")
    train.add_argument("--learning-rate", type=float)
    train.add_argument("--weight-decay", type=float, default=0.0)
    train.add_argument("--micro-batch-size", type=int, default=1)
    train.add_argument("--gradient-accumulation", type=int, default=16)
    train.add_argument("--epochs", type=int, default=1)
    train.add_argument("--max-length", type=int, default=4096)
    train.add_argument("--max-new-tokens", type=int)
    train.add_argument("--truncate-long-prompts", action=argparse.BooleanOptionalAction, default=True)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--early-stopping", action=argparse.BooleanOptionalAction, default=True)
    train.add_argument("--early-stopping-steps", type=int, default=150)
    train.add_argument("--early-stopping-max-evals", type=int, default=6)
    train.add_argument("--early-stopping-samples", type=int, default=128)
    train.add_argument("--early-stopping-seed", type=int, default=42)
    train.add_argument("--early-stopping-patience", type=int, default=2)
    train.add_argument("--early-stopping-min-delta", type=float, default=0.001)
    train.add_argument("--projection-scope", choices=("all-linear", "o-proj"), default="all-linear")
    train.add_argument("--projection", choices=("none", "task-depth", "all-depths"), default="task-depth")
    train.add_argument("--route-depths", type=int, nargs="+")
    train.add_argument("--depth-schedule", type=int, nargs="+")
    train.add_argument("--stat-samples", type=int, default=64)
    train.add_argument("--stat-vectors-per-call", type=int, default=4)
    train.add_argument("--stat-vectors-per-layer", type=int, default=256)
    train.add_argument("--basis-max-rank", type=int, default=128)
    train.add_argument("--basis-residual-tolerance", type=float, default=0.05)
    train.add_argument("--projection-tolerance", type=float, default=1e-4)
    train.add_argument("--rank", type=int, default=16)
    train.add_argument("--alpha", type=int, default=32)
    train.add_argument("--env-file", default=".env")
    train.add_argument("--wandb-project", default="ouro-continual-learning")
    train.add_argument("--wandb-entity")
    train.add_argument("--wandb-run-name")
    train.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="disabled")
    train.add_argument("--train-only", action="store_true")
    train.add_argument("--resume-stage", type=int)
    train.add_argument("--resume-checkpoint")
    train.add_argument("--resume-summary")
    inference_options(train)

    evaluate = sub.add_parser("evaluate", help="Evaluate saved checkpoints; new split uses a separate output")
    evaluate.add_argument("--run-dir", type=Path, required=True)
    evaluate.add_argument("--output-dir", type=Path)
    evaluate.add_argument("--split", choices=("eval", "test"))
    evaluate.add_argument("--checkpoint-scope", choices=("final", "all"), default="final")
    inference_options(evaluate)

    base = sub.add_parser("base", help="Evaluate an untouched model on all eight tasks")
    base.add_argument("--model", default=MODEL)
    base.add_argument("--data-root", default=DATA_ROOT)
    base.add_argument("--output-dir", type=Path, required=True)
    base.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    base.add_argument("--split", choices=("eval", "test"), default="test")
    base.add_argument("--limit", type=int)
    base.add_argument("--loop-depth", type=int, default=4)
    base.add_argument("--max-length", type=int, default=4096)
    base.add_argument("--max-new-tokens", type=int)
    base.add_argument("--seed", type=int, default=42)
    inference_options(base)

    test = sub.add_parser("test-seeds", help="Test the five existing direct fine-tuning runs")
    test.add_argument("--seed", type=int, choices=range(42, 47), required=True)
    test.add_argument("--output-root", type=Path, default=TEST_OUTPUT)
    test.add_argument("--prepare-only", action="store_true")
    inference_options(test)
    summarize = sub.add_parser("summarize", help="Compute test means and sample standard deviations")
    summarize.add_argument("--output-root", type=Path, default=TEST_OUTPUT)
    summarize.add_argument("--if-ready", action="store_true")
    recompute = sub.add_parser("recompute", help="Rescore saved predictions without inference")
    recompute.add_argument("run_dirs", nargs="+", type=Path)
    validate = sub.add_parser("validate", help="Validate eight-task data or GPU/model execution")
    validate.add_argument("--kind", choices=("data", "model", "gpu"), default="data")
    validate.add_argument("--data-root", default=DATA_ROOT)
    validate.add_argument("--model", default=MODEL)
    validate.add_argument("--loops", type=int, nargs="+", default=[1, 2, 4])
    validate.add_argument("--prompt", default="The future of AI is")
    validate.add_argument("--atol", type=float, default=0.05)
    validate.add_argument("--rtol", type=float, default=0.05)
    setup = sub.add_parser("setup", help="Provision environments or fetch pinned inputs")
    setup.add_argument("action", choices=("cpu", "gpu", "assets", "data"))
    worker = sub.add_parser("worker", help="Internal worker invoked by the unified entry point")
    worker.add_argument("--run-dir", type=Path, required=True)
    worker.add_argument("--checkpoint", required=True)
    worker.add_argument("--loop-depth", type=int, required=True)
    worker.add_argument("--tasks", nargs="+", choices=TASKS, required=True)
    inference_options(worker)
    report = sub.add_parser("report", help="Internal worker invoked by the unified entry point")
    report.add_argument("--run-dir", type=Path, required=True)
    report.add_argument("--checkpoint", required=True)
    for command in sub.choices.values():
        command.add_argument("--dry-run", action="store_true", help="Print resolved settings; no execution or writes")
    args = parser.parse_args(argv)
    positive = ["loops", "eval_loops", "loop_depth", "train_limit", "eval_limit", "limit", "micro_batch_size",
                "gradient_accumulation", "epochs", "max_length", "max_new_tokens", "batch_size", "rank", "alpha",
                "stat_samples", "stat_vectors_per_call", "stat_vectors_per_layer", "basis_max_rank",
                "early_stopping_steps", "early_stopping_max_evals", "early_stopping_samples", "early_stopping_patience"]
    for name in positive:
        value = getattr(args, name, None)
        values = value if isinstance(value, list) else [value]
        if any(v is not None and v <= 0 for v in values):
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if hasattr(args, "gpu_memory_utilization") and not 0 < args.gpu_memory_utilization <= 1:
        parser.error("--gpu-memory-utilization must be in (0,1]")
    if getattr(args, "max_length", 2) < 2:
        parser.error("--max-length must be at least 2")
    if args.command == "train":
        args.eval_tasks = args.eval_tasks or list(args.tasks)
        args.eval_loops = args.eval_loops or args.loops
        args.learning_rate = args.learning_rate if args.learning_rate is not None else (1e-5 if args.method in {"full", "projected"} else 1e-4)
        args.route_depths = args.route_depths or [ROUTE_DEPTHS[TASKS.index(t)] for t in args.tasks]
        args.depth_schedule = args.depth_schedule or [args.loops] * len(args.tasks)
        args.eval_seen_only = True
        if len(set(args.tasks)) != len(args.tasks) or not set(args.eval_tasks) <= set(args.tasks):
            parser.error("Tasks must be distinct; eval tasks must be a subset of training tasks")
        if not math.isfinite(args.learning_rate) or args.learning_rate <= 0 or not math.isfinite(args.weight_decay) or args.weight_decay < 0:
            parser.error("Learning rate must be finite and positive; weight decay finite and nonnegative")
        if not math.isfinite(args.early_stopping_min_delta) or args.early_stopping_min_delta < 0:
            parser.error("Early stopping min delta must be finite and nonnegative")
        if not 0 <= args.basis_residual_tolerance <= 1 or not 0 < args.projection_tolerance < 1:
            parser.error("Invalid basis residual or projection tolerance")
        if len(args.route_depths) != len(args.tasks) or len(args.depth_schedule) != len(args.tasks):
            parser.error("Provide one route depth and loop schedule entry per task")
        if any(k < 1 for k in args.depth_schedule):
            parser.error("Depth schedule values must be positive")
        if args.method == "projected" or args.method == "grouped" and args.projection != "none":
            depths = args.depth_schedule if args.method == "grouped" else [args.loops] * len(args.tasks)
            if any(d < 0 or d >= k for d, k in zip(args.route_depths, depths)):
                parser.error("Every route depth must satisfy 0 <= depth < K")
            if args.method == "grouped" and depths != [4] * len(args.tasks):
                parser.error("Grouped historical protection requires fixed K=4")
        if args.resume_stage is not None:
            if args.method != "lora" or not args.resume_checkpoint or not args.resume_summary:
                parser.error("Resume requires method=lora, --resume-checkpoint and --resume-summary")
            if not 0 <= args.resume_stage <= len(args.tasks):
                parser.error("Resume stage must identify an existing task stage")
    return args
