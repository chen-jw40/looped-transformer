import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from ouro_pipeline.evaluation import evaluation_root
from scripts.parameters import REPO_ROOT, parse_args
from scripts.pbs_launch import arguments


class PBSConfigurationTests(unittest.TestCase):
    def test_every_pbs_can_preview_its_actual_settings_without_execution(self):
        expected = {"train": ["train"], "base": ["base"], "evaluate": ["evaluate"],
                    "test_seeds": ["test-seeds"], "validate": ["validate", "validate"]}
        with tempfile.TemporaryDirectory() as temp:
            output = str(Path(temp) / "must_not_exist")
            env = {**os.environ, "PBS_DRY_RUN": "1", "PBS_O_WORKDIR": str(REPO_ROOT),
                   "RUN_DIR": output, "EVAL_DIR": output + "_eval", "METHOD": "full",
                   "SEED": "43", "TEST_SEED": "44", "SPLIT": "test", "CHECKPOINT_SCOPE": "final"}
            for name, commands in expected.items():
                path = REPO_ROOT / "pbs" / f"{name}.pbs"
                subprocess.run(["bash", "-n", str(path)], check=True)
                result = subprocess.run(["bash", str(path)], env=env, check=True,
                                        capture_output=True, text=True)
                text = result.stdout.strip()
                records = []
                while text:
                    record, end = json.JSONDecoder().raw_decode(text)
                    records.append(record)
                    text = text[end:].strip()
                self.assertEqual([r["command"] for r in records], commands)
                self.assertTrue(all(r["dry_run"] for r in records))
                if name == "train":
                    self.assertEqual(records[0]["method"], "full")
                    self.assertEqual(records[0]["learning_rate"], 1e-5)
                    self.assertEqual(records[0]["seed"], 43)
                if name == "test_seeds":
                    self.assertEqual(records[0]["seed"], 44)
                    self.assertTrue(records[0]["source_run"].endswith("seed44"))
            self.assertFalse(Path(output).exists())
            self.assertFalse(Path(output + "_eval").exists())

    def test_pbs_values_preserve_booleans_lists_paths_and_generation_caps(self):
        settings = {"output_dir": "runs/path with spaces", "tasks": ["FOMC"],
                    "early_stopping": False, "truncate_long_prompts": False, "train_only": True,
                    "route_depths": [0], "loops": 2,
                    "temperature": 0.3, "max_new_tokens_by_task": {"FOMC": 17},
                    "learning_rate": 2e-5, "dry_run": False}
        with patch.dict(os.environ, {"PBS_DRY_RUN": "0"}):
            args = parse_args(arguments("train", settings))
        self.assertFalse(args.early_stopping)
        self.assertFalse(args.truncate_long_prompts)
        self.assertTrue(args.train_only)
        self.assertFalse(args.dry_run)
        self.assertEqual(str(args.output_dir), settings["output_dir"])
        self.assertEqual(args.max_new_tokens_by_task["FOMC"], 17)
        self.assertEqual(args.temperature, 0.3)
        self.assertEqual(args.loops, 2)

    def test_evaluation_overrides_reach_saved_protocol_and_cannot_mix_on_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            source, output = Path(temp) / "source", Path(temp) / "output"
            (source / "checkpoints/01_after_FOMC").mkdir(parents=True)
            original = {"config": {"tasks": ["FOMC"], "eval_tasks": ["FOMC"], "loops": 4,
                                   "eval_split": "eval", "max_length": 4096, "max_new_tokens": 100,
                                   "depth_schedule": [4], "model": "model", "data_root": "data"}}
            raw = json.dumps(original)
            (source / "summary.json").write_text(raw)
            argv = ["evaluate", "--run-dir", str(source), "--output-dir", str(output),
                    "--split", "test", "--eval-loops", "2", "--max-length", "256",
                    "--eval-limit", "3", "--max-new-tokens-by-task", "FOMC=17",
                    "--temperature", "0.3", "--no-truncate-long-prompts"]
            args = parse_args(argv)
            evaluation_root(args)
            summary = json.loads((output / "summary.json").read_text())
            config = summary["config"]
            self.assertEqual(config["eval_loops"], 2)
            self.assertNotIn("depth_schedule", config)
            self.assertEqual(config["max_length"], 256)
            self.assertEqual(config["eval_limit"], 3)
            self.assertIsNone(config["max_new_tokens"])
            self.assertEqual(config["max_new_tokens_by_task"]["FOMC"], 17)
            self.assertFalse(config["truncate_long_prompts"])
            self.assertEqual(config["temperature"], 0.3)
            self.assertEqual(evaluation_root(args), output)
            args.temperature = 0.7
            with self.assertRaises(ValueError):
                evaluation_root(args)
            self.assertEqual((source / "summary.json").read_text(), raw)

    def test_invalid_generation_values_fail_before_execution(self):
        for extra in (["--temperature", "nan"], ["--temperature", "-1"],
                      ["--max-new-tokens-by-task", "FOMC=0"],
                      ["--max-new-tokens-by-task", "unknown=8"],
                      ["--max-new-tokens-by-task", "FOMC=8", "FOMC=16"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(["base", "--output-dir", "unused", *extra])
