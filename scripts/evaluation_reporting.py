"""Report completed continual-learning evaluations to W&B."""


def log_performance_matrix(run, matrix, checkpoint, stage, aggregate):
    """Upload the complete task-by-checkpoint matrix after a training stage."""
    if run is None:
        return
    import wandb

    rows = []
    for row_stage, (row_checkpoint, task_results) in enumerate(matrix.items(), 1):
        if row_checkpoint[:2].isdigit():
            row_stage = int(row_checkpoint[:2])
        for task, result in task_results.items():
            rows.append([row_stage, row_checkpoint, task, result["metric"], result["value"]])
    table = wandb.Table(columns=["stage", "checkpoint", "task", "metric", "value"], data=rows)
    current = matrix[checkpoint]
    payload = {
        "eval/stage": stage,
        "eval/performance_matrix": table,
        **{f"eval/{result['metric']}/{task}": result["value"] for task, result in current.items()},
    }
    average = aggregate["checkpoint_macro_average_available_tasks"][checkpoint]
    if average is not None:
        payload["eval/macro_average_available_tasks"] = average
    run.log(payload)
    run.summary["performance_matrix"] = matrix
