#!/usr/bin/env python3
"""Evaluate all saved continual checkpoints with isolated vLLM processes.

Run this script on the GPU host, outside either Apptainer image. Each vLLM
worker exits before the next checkpoint or loop depth is loaded.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def checkpoint_plan(summary, run_dir):
    config = summary["config"]
    tasks = config["tasks"]
    names = []
    for stage, task in enumerate(tasks, 1):
        checkpoint = f"{stage:02d}_after_{task}"
        if (run_dir / "checkpoints" / checkpoint).is_dir():
            names.append((checkpoint, stage))
    return names


def tasks_by_depth(summary, run_dir, checkpoint, stage):
    config = summary["config"]
    tasks = config["tasks"]
    checkpoint_path = run_dir / "checkpoints" / checkpoint
    is_lora = (checkpoint_path / "adapter_config.json").is_file()
    seen_only = (not is_lora or "depth_schedule" in config or config.get("eval_seen_only", False))
    requested = config.get("eval_tasks") or tasks
    selected = [task for task in requested if not seen_only or stage == 0 or task in tasks[:stage]]
    existing = summary.get("evaluations", {}).get(checkpoint, {})
    grouped = {}
    for task in selected:
        if task in existing:
            continue
        depth = (config["depth_schedule"][tasks.index(task)] if "depth_schedule" in config
                 else config.get("eval_loops", config["loops"]))
        grouped.setdefault(depth, []).append(task)
    return grouped, selected


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--batch-size", type=int, help="Override automatic GPU-memory-based batch size")
    p.add_argument("--gpu-memory-utilization", type=float)
    args = p.parse_args(argv)
    if args.batch_size is not None and args.batch_size <= 0:
        p.error("--batch-size must be positive")
    if args.gpu_memory_utilization is not None and not 0 < args.gpu_memory_utilization <= 1:
        p.error("--gpu-memory-utilization must be in (0, 1]")
    return args


def main(argv=None):
    args = parse_args(argv)
    run_dir = args.run_dir.resolve()
    summary_path = run_dir / "summary.json"
    with summary_path.open(encoding="utf-8") as handle:
        summary = json.load(handle)
    planned = checkpoint_plan(summary, run_dir)
    if not planned:
        raise FileNotFoundError(f"No saved checkpoints under {run_dir}")
    for checkpoint, stage in planned:
        # Read fresh state so a previous worker's completed tasks survive a restart.
        with summary_path.open(encoding="utf-8") as handle:
            summary = json.load(handle)
        grouped, selected = tasks_by_depth(summary, run_dir, checkpoint, stage)
        for depth, tasks in grouped.items():
            command = ["bash", str(REPO_ROOT / "scripts" / "vllm_python.sh"),
                       str(REPO_ROOT / "scripts" / "evaluate_continual_vllm.py"),
                       "--run-dir", str(run_dir), "--checkpoint", checkpoint,
                       "--loop-depth", str(depth), "--tasks", *tasks]
            if args.batch_size is not None:
                command += ["--batch-size", str(args.batch_size)]
            if args.gpu_memory_utilization is not None:
                command += ["--gpu-memory-utilization", str(args.gpu_memory_utilization)]
            subprocess.run(command, cwd=REPO_ROOT, check=True)
        with summary_path.open(encoding="utf-8") as handle:
            summary = json.load(handle)
        missing = set(selected) - set(summary.get("evaluations", {}).get(checkpoint, {}))
        if missing:
            raise RuntimeError(f"{checkpoint}: evaluation is missing {sorted(missing)}")
        subprocess.run(["bash", str(REPO_ROOT / "scripts" / "gpu_python.sh"),
                        str(REPO_ROOT / "scripts" / "report_eval_wandb.py"),
                        "--run-dir", str(run_dir), "--checkpoint", checkpoint],
                       cwd=REPO_ROOT, check=True)


if __name__ == "__main__":
    main()
