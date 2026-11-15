import json
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts.prepare_data import DATASETS, convert_records, prepare_data
from scripts.parameters import CL15_TASKS, PRIMARY_METRICS, parse_args, task_epochs, training_config, generation_limits


def test_cl15_is_available_through_training_and_worker_without_changing_trace_defaults():
    assert len(CL15_TASKS) == len(set(CL15_TASKS)) == 15
    for method in ("full", "projected"):
        args = parse_args(["train", "--method", method, "--output-dir", "runs/unused", "--tasks", *CL15_TASKS,
                           "--checkpoint-scope", "all"])
        assert all(task_epochs(args, task) == 2 for task in CL15_TASKS)
        assert all(training_config(args)["primary_metrics"][task] == "accuracy" for task in CL15_TASKS)
        assert not args.early_stopping
        assert args.eval_tasks == CL15_TASKS
        assert all(generation_limits(training_config(args))[task] == 32 for task in CL15_TASKS)
    args = parse_args(["worker", "--run-dir", "runs/unused", "--checkpoint", "15_after_yahoo",
                       "--loop-depth", "4", "--tasks", *CL15_TASKS])
    assert args.tasks == CL15_TASKS
    original = training_config(parse_args(["train", "--output-dir", "runs/unused"]))
    assert original["primary_metrics"] == PRIMARY_METRICS
    assert original["epochs_by_task"]["MeetingBank"] == 7


def test_released_label_templates_and_copa_do_not_reveal_the_answer():
    rows = [{"sentence": "A: one\nB: two", "label": "B"}]
    out = convert_records(rows, ["A", "B"], "COPA", "COPA", "unused")
    assert out == [{"prompt": "Task:COPA\nDataset:COPA\nA: one\nB: two\nAnswer:", "answer": "B"}]
    out = convert_records([{"sentence": "Text: nice", "label": "positive"}],
                          ["negative", "positive"], "SC", "yelp", "Classify.\n")
    assert out[0]["prompt"] == "Task:SC\nDataset:yelp\nClassify.\nOption: negative, positive \nText: nice\nAnswer:"
    assert out[0]["answer"] == "positive"
    with pytest.raises(ValueError, match="Invalid released"):
        convert_records(rows, ["True", "False"], "COPA", "COPA", "")


def test_preparation_preserves_counts_and_records_duplicate_validation_provenance(tmp_path):
    source = tmp_path / "external/O-LoRA/CL_Benchmark"
    instructions = {}
    for category in {value.split('/')[0] for value in DATASETS.values()} - {"COPA"}:
        instructions[category] = [{"instruction": "Choose.\n"}]
    directory = source.parent / "configs"
    directory.mkdir(parents=True)
    (directory / "instruction_config.json").write_text(json.dumps(instructions))
    for relative in DATASETS.values():
        task = source / relative
        task.mkdir(parents=True)
        (task / "labels.json").write_text('["A", "B"]')
        (task / "train.json").write_text('[{"sentence":"train", "label":"A"}]')
        for split in ("dev", "test"):
            records = [{"sentence": "heldout", "label": "B"}]
            if relative == "NLI/MNLI":
                records.append({"sentence": "unlabeled", "label": "-"})
            (task / f"{split}.json").write_text(json.dumps(records))
    output = tmp_path / "runs/study/data"
    with patch("scripts.prepare_data.REPO_ROOT", tmp_path):
        manifest = prepare_data(output, source)
        with pytest.raises(FileExistsError):
            prepare_data(output, source)
        with pytest.raises(ValueError, match="runs/"):
            prepare_data(tmp_path / "result/new", source)
    assert len(manifest["prepared"]) == 45
    assert manifest["task_order"] == CL15_TASKS
    assert all(x["dev_test_identical"] for x in manifest["tasks"].values())
    assert manifest["tasks"]["MNLI"]["counts"]["test"] == 1
    assert [x["excluded_unlabeled_indices"] for x in manifest["prepared"]
            if x["task"] == "MNLI" and x["split"] == "test"] == [[1]]
    for task in CL15_TASKS:
        data = json.loads((output / task / "train.json").read_text())
        assert data[0]["answer"] == "A" and "heldout" not in data[0]["prompt"]


def test_label_accuracy_and_continual_metrics_cover_all_fifteen_tasks():
    from ouro_pipeline.metrics import evaluate_task
    from ouro_pipeline.training import continual_aggregates, continual_metrics

    evaluations = {}
    for stage, task in enumerate(CL15_TASKS, 1):
        evaluations[f"{stage:02d}_after_{task}"] = {
            learned: evaluate_task(learned, ["True", "True."], ["True", "True"])
            for learned in CL15_TASKS[:stage]}
    assert sum(len(x) for x in evaluations.values()) == 120
    matrix, forgetting = continual_metrics(evaluations, CL15_TASKS)
    aggregate = continual_aggregates(matrix, forgetting, CL15_TASKS)
    assert aggregate["final_macro_average"] == .5
    assert aggregate["backward_transfer"] == 0
    assert aggregate["backward_transfer_task_count"] == 14
    assert evaluations["01_after_MNLI"]["MNLI"]["protocol"] == "CL15 label exact match"
