"""Verify benchmark timing and Reviewer retry counts without external services."""

import argparse
import json
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR))

from data_test import run_calculation_evaluation as benchmark


class CalculationEvaluationTimingTests(unittest.TestCase):
    def test_default_max_review_rounds_is_three(self):
        with (
            patch.object(sys, "argv", ["run_calculation_evaluation.py"]),
            patch.object(benchmark, "run", return_value=0) as run,
        ):
            self.assertEqual(benchmark.main(), 0)
        self.assertEqual(run.call_args.args[0].max_review_rounds, 3)

    def test_max_review_rounds_can_be_overridden(self):
        with (
            patch.object(sys, "argv", ["run_calculation_evaluation.py", "--max-review-rounds", "5"]),
            patch.object(benchmark, "run", return_value=0) as run,
        ):
            self.assertEqual(benchmark.main(), 0)
        self.assertEqual(run.call_args.args[0].max_review_rounds, 5)

    def run_case(self, graph, evaluate, timestamps):
        item = {
            "id": "CALC-001",
            "question": "Question?",
            "answer": {"value": 1, "unit": "lần"},
            "metric": "test",
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results.jsonl"
            args = argparse.Namespace(
                dataset=Path("unused.json"),
                output=output,
                resume=True,
                limit=None,
                max_review_rounds=2,
                evaluation_max_tokens=300,
            )
            clock = SimpleNamespace(monotonic=Mock(side_effect=timestamps))
            with (
                patch.object(benchmark, "_load_dataset", return_value=({}, [item])),
                patch.object(benchmark, "build_expansion_retrieval_solving_graph", return_value=graph),
                patch.object(benchmark, "LLMJudge"),
                patch.object(benchmark, "solving_log_session", return_value=nullcontext()),
                patch.object(benchmark, "evaluate_answer", evaluate),
                patch.object(benchmark, "time", clock),
            ):
                self.assertEqual(benchmark.run(args), 0)
            return json.loads(output.read_text(encoding="utf-8"))

    def test_completed_question_records_pipeline_evaluation_and_total(self):
        graph = Mock()
        graph.invoke.return_value = {
            "result": {
                "answer": "1 lần",
                "review_history": [
                    {"entity_index": 0, "decision": "retry"},
                    {"entity_index": 0, "decision": "approved"},
                    {"entity_index": 1, "decision": "retry"},
                    {"entity_index": 1, "decision": "unresolved"},
                ],
            }
        }
        record = self.run_case(
            graph, Mock(return_value={"correct": True}), [10, 12.2, 12.3, 13.5, 13.7]
        )
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["evaluation_status"], "completed")
        self.assertEqual(record["pipeline_seconds"], 2.2)
        self.assertEqual(record["evaluation_seconds"], 1.2)
        self.assertEqual(record["elapsed_seconds"], 3.7)
        self.assertEqual(record["review_rounds"], 4)
        self.assertEqual(record["retry_count"], 2)

    def test_pipeline_failure_still_records_elapsed_time(self):
        graph = Mock()
        graph.invoke.side_effect = RuntimeError("pipeline failed")
        evaluate = Mock()
        record = self.run_case(graph, evaluate, [10, 12, 12.1])
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["pipeline_seconds"], 2)
        self.assertEqual(record["elapsed_seconds"], 2.1)
        self.assertIsNone(record["review_rounds"])
        self.assertIsNone(record["retry_count"])
        self.assertNotIn("evaluation_seconds", record)
        evaluate.assert_not_called()

    def test_evaluation_failure_still_records_both_times(self):
        graph = Mock()
        graph.invoke.return_value = {
            "result": {"answer": "1 lần", "review_history": []}
        }
        record = self.run_case(
            graph, Mock(side_effect=RuntimeError("evaluation failed")), [10, 12, 12.1, 13, 13.2]
        )
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["evaluation_status"], "failed")
        self.assertEqual(record["pipeline_seconds"], 2)
        self.assertEqual(record["evaluation_seconds"], 0.9)
        self.assertEqual(record["elapsed_seconds"], 3.2)
        self.assertEqual(record["review_rounds"], 0)
        self.assertEqual(record["retry_count"], 0)

    def test_completed_review_without_retry(self):
        graph = Mock()
        graph.invoke.return_value = {
            "result": {
                "answer": "1 lần",
                "review_history": [{"entity_index": 0, "decision": "approved"}],
            }
        }
        record = self.run_case(
            graph, Mock(return_value={"correct": True}), [10, 12, 12, 13, 13]
        )
        self.assertEqual(record["review_rounds"], 1)
        self.assertEqual(record["retry_count"], 0)


if __name__ == "__main__":
    unittest.main()
