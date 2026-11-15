import copy
import json
import os
import subprocess
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from ouro_pipeline import recovery, training
from ouro_pipeline.data import MixedAnswerOnlyCollator
from ouro_pipeline.evaluation import checkpoint_plan, evaluation_root, tasks_by_depth
from ouro_pipeline.joint_training import prepare_mix
from ouro_pipeline import joint_training
from scripts.checkpoint_reporting import run as report_checkpoint
from scripts.parameters import REPO_ROOT, TASKS, TRACE_EPOCHS, parse_args
from tests.test_early_stopping import TinyModel, Tokenizer


def mix_args(tmp_path):
    data = tmp_path / "data"
    for task in ("FOMC", "Py150"):
        (data / task).mkdir(parents=True)
        (data / task / "train.json").write_text(json.dumps([
            {"prompt": f"Q{i}", "answer": "A"} for i in range(7)]))
    # No eval/test files: building the training pool must never load either split.
    return parse_args(["train", "--method", "joint", "--output-dir", str(tmp_path / "out"),
                       "--data-root", str(data), "--tasks", "FOMC", "Py150", "--train-limit", "5",
                       "--max-length", "20", "--gradient-accumulation", "2"])


def test_pool_preserves_subsets_and_exact_per_task_exposures(tmp_path):
    args = mix_args(tmp_path)
    mixed, unique, sources, protocol = prepare_mix(args)
    assert len(unique) == 10 and len(mixed) == 40
    counts = Counter((row["_task"], row["prompt"]) for row in mixed)
    assert set(counts.values()) == {3, 5}
    for source in sources:
        assert source["selected_samples"] == 5 and source["source_samples"] == 7
        assert len(source["selected_indices"]) == 5
        assert source["sha256"] and source["split"] == "train"
    assert protocol["micro_steps"] == 5 and protocol["optimizer_steps"] == 3
    assert prepare_mix(args) == (mixed, unique, sources, protocol)
    args.epochs, args.epochs_by_task = 2, None
    assert len(prepare_mix(args)[0]) == 20


def test_mixed_batch_preserves_task_truncation_and_answer_labels():
    class DistinctTokenizer(Tokenizer):
        def encode(self, text, **kwargs):
            return [int(char) + 3 for char in text]

    collator = MixedAnswerOnlyCollator(DistinctTokenizer(), max_length=6, prompt_truncation="right")
    records = [{"prompt": "123456", "answer": "7", "_task": task} for task in ("FOMC", "Py150")]
    batch = collator(records)
    assert batch["input_ids"].tolist() == [[1, 4, 5, 6, 10, 2], [1, 7, 8, 9, 10, 2]]
    assert batch["labels"].tolist() == [[-100, -100, -100, -100, 10, 2]] * 2
    with pytest.raises(ValueError, match="prompt requires"):
        MixedAnswerOnlyCollator(DistinctTokenizer(), 6, prompt_truncation="error")(records)


def test_joint_training_and_optimizer_resume_use_entire_mixture(tmp_path):
    args = mix_args(tmp_path)
    mixed, unique, _, _ = prepare_mix(args)
    collator = MixedAnswerOnlyCollator(Tokenizer(), args.max_length)
    initial = TinyModel()
    reference = copy.deepcopy(initial)
    options = dict(preselected=True, epochs_override=1, collator=collator)
    with patch.object(training, "move", side_effect=lambda batch, _: batch), \
         patch.dict(os.environ, {"OURO_RECOVERY_ENABLED": "0"}):
        expected = training.train_task(reference, Tokenizer(), mixed, args, "joint", **options)
    assert expected["samples"] == 40  # Not capped to the per-task train_limit=5.
    assert expected["micro_steps"] == 5 and expected["optimizer_steps"] == 3
    resumed = copy.deepcopy(initial)
    with patch.object(training, "move", side_effect=lambda batch, _: batch), \
         patch.dict(os.environ, {"OURO_RECOVERY_ENABLED": "1"}):
        with patch.object(recovery, "deadline_reached", return_value=True), pytest.raises(recovery.TrainingPaused):
            training.train_task(resumed, Tokenizer(), mixed, args, "joint", **options)
        resumed = copy.deepcopy(initial)
        with patch.object(recovery, "deadline_reached", return_value=False):
            actual = training.train_task(resumed, Tokenizer(), mixed, args, "joint", **options)
    assert actual == expected
    torch.testing.assert_close(reference.weight, resumed.weight, rtol=0, atol=0)


def test_final_joint_checkpoint_tests_all_tasks_and_reports_no_forgetting(tmp_path):
    source = tmp_path / "source"
    (source / "checkpoints/joint_final").mkdir(parents=True)
    config = dict(method="joint", tasks=["FOMC", "Py150"], eval_split="test", loops=4,
                  eval_loops=4, model="models/Ouro", data_root="data", wandb_mode="disabled")
    summary = dict(config=config, evaluations={"joint_final": {
        "FOMC": {"accuracy": .8, "samples": 10}, "Py150": {"similarity": 60, "samples": 20}}})
    (source / "summary.json").write_text(json.dumps(summary))
    assert checkpoint_plan(summary, source) == [("joint_final", 2)]
    empty = {**summary, "evaluations": {}}
    assert tasks_by_depth(empty, source, "joint_final", 2) == ({4: ["FOMC", "Py150"]}, ["FOMC", "Py150"])
    report_checkpoint(SimpleNamespace(run_dir=source, checkpoint="joint_final"))
    report = json.loads((source / "summary.json").read_text())
    assert report["continual_aggregates"]["final_macro_average"] == pytest.approx(.7)
    assert report["forgetting"] == {}
    assert report["continual_aggregates"]["backward_transfer"] is None
    args = parse_args(["evaluate", "--run-dir", str(source), "--output-dir", str(tmp_path / "eval"),
                       "--split", "eval"])
    root = evaluation_root(args)
    assert (root / "checkpoints/joint_final").resolve() == source / "checkpoints/joint_final"
    assert json.loads((root / "summary.json").read_text())["evaluations"] == {}


def test_joint_run_exports_standalone_checkpoint_and_validates_completed_resume(tmp_path):
    args = mix_args(tmp_path)
    for task in args.tasks:
        (Path(args.data_root) / task / "test.json").write_text("[]")
    model_source = tmp_path / "model"
    model_source.mkdir()
    for name in ("modeling_ouro.py", "configuration_ouro.py"):
        (model_source / name).write_text("# remote code\n")
    args.model = str(model_source)

    class ExportModel(TinyModel):
        def gradient_checkpointing_enable(self, **kwargs):
            pass

        def save_pretrained(self, path, **kwargs):
            (path / "config.json").write_text("{}")
            (path / "model.safetensors").write_bytes(b"weights")

    class ExportTokenizer(Tokenizer):
        def save_pretrained(self, path):
            (path / "tokenizer_config.json").write_text("{}")

    with patch.object(torch.cuda, "is_available", return_value=True), \
         patch.object(torch.cuda, "is_bf16_supported", return_value=True), \
         patch.object(joint_training, "load_ouro", return_value=ExportModel()), \
         patch.object(joint_training, "load_tokenizer", return_value=ExportTokenizer()), \
         patch.object(training, "train_task", return_value={"samples": 40}) as train:
        joint_training.run(args)
    assert train.call_args.kwargs["preselected"] is True
    saved = json.loads((args.output_dir / "summary.json").read_text())
    assert saved["training_status"] == "complete"
    assert saved["training"][0]["training_exposures"] == 40
    assert (args.output_dir / "checkpoints/joint_final/modeling_ouro.py").read_text() == "# remote code\n"
    args.resume = True
    with patch.object(joint_training, "load_ouro") as load:
        joint_training.run(args)
        load.assert_not_called()
    args.learning_rate *= 2
    with pytest.raises(ValueError, match="original configuration"):
        joint_training.run(args)


@pytest.mark.parametrize("flags", [["--early-stopping"], ["--checkpoint-scope", "all"]])
def test_joint_rejects_acquisition_stage_evaluation_and_early_stopping(flags):
    with pytest.raises(SystemExit):
        parse_args(["train", "--method", "joint", "--output-dir", "runs/unused", *flags])


def test_joint_pbs_resolves_formal_budget_without_writes(tmp_path):
    env = {**os.environ, "ALGORITHM": "mixed", "PBS_DRY_RUN": "1", "PBS_O_WORKDIR": str(REPO_ROOT),
           "RUN_DIR": str(tmp_path / "unused"), "BENCHMARK": "trace", "SMOKE": "0"}
    for key in ("CODE_DIR", "DATA_ROOT", "RESUME"):
        env.pop(key, None)
    result = subprocess.run(["bash", "pbs/train.pbs"], cwd=REPO_ROOT, env=env,
                            capture_output=True, text=True, check=True)
    args = json.loads(result.stdout)
    assert args["method"] == "joint" and args["tasks"] == TASKS
    assert args["epochs_by_task"] == TRACE_EPOCHS and args["eval_limit"] is None
    assert args["checkpoint_scope"] == "final" and args["eval_split"] == "test"
    assert not (tmp_path / "unused").exists()
