import sys
import types
import unittest
from unittest.mock import patch

from scripts.evaluation_reporting import log_performance_matrix


class FakeRun:
    def __init__(self):
        self.logged = []
        self.summary = {}

    def log(self, payload):
        self.logged.append(payload)


class FullWandbReportingTests(unittest.TestCase):
    def test_stage_upload_contains_complete_matrix_and_current_scores(self):
        matrix = {
            "01_after_FOMC": {"FOMC": {"metric": "accuracy", "value": 0.8}},
            "02_after_Py150": {
                "FOMC": {"metric": "accuracy", "value": 0.6},
                "Py150": {"metric": "similarity", "value": 70.0},
            },
        }
        aggregate = {
            "checkpoint_macro_average_available_tasks": {
                "01_after_FOMC": 0.8,
                "02_after_Py150": 0.65,
            },
        }
        fake_wandb = types.SimpleNamespace(Table=lambda **kwargs: kwargs)
        run = FakeRun()
        with patch.dict(sys.modules, {"wandb": fake_wandb}):
            log_performance_matrix(run, matrix, "02_after_Py150", 2, aggregate)

        self.assertEqual(len(run.logged), 1)
        payload = run.logged[0]
        self.assertEqual(payload["eval/stage"], 2)
        self.assertEqual(payload["eval/accuracy/FOMC"], 0.6)
        self.assertEqual(payload["eval/similarity/Py150"], 70.0)
        self.assertEqual(payload["eval/macro_average_available_tasks"], 0.65)
        self.assertEqual(len(payload["eval/performance_matrix"]["data"]), 3)
        self.assertEqual(run.summary["performance_matrix"], matrix)


if __name__ == "__main__":
    unittest.main()
