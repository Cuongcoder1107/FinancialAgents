"""Tests for the shared judge and four-system rejudging workflow."""

import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from data_test import llm_judge, rejudge_benchmarks


class SharedJudgeTests(unittest.TestCase):
    def test_judge_returns_llm_verdict_without_numeric_comparison(self):
        response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content='{"correct": true, "reason": "Matched"}'
        ))])
        client = Mock()
        client.chat.completions.create.return_value = response
        with (
            patch.object(llm_judge, "llm_config", return_value={
                "api_key": "test-key", "base_url": "https://example.invalid/v1/chat/completions",
                "model": "test-model", "provider": "test", "timeout": "30",
            }),
            patch.object(llm_judge, "OpenAI", return_value=client),
        ):
            judge = llm_judge.LLMJudge()
            result = judge.evaluate(
                question="Question", system_answer="42%", gold_answer={"value": 1, "unit": "%"},
                rounding_decimals=2,
            )
        self.assertTrue(result["correct"])
        payload = json.loads(client.chat.completions.create.call_args.kwargs["messages"][1]["content"])
        self.assertEqual(payload["system_answer"], "42%")
        self.assertEqual(payload["reference_answer"]["value"], 1)

    def test_invalid_verdict_raises(self):
        judge = object.__new__(llm_judge.LLMJudge)
        judge.model, judge.provider, judge.max_tokens = "test", "test", 500
        judge.client = Mock()
        judge.client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"correct": "true", "reason": "x"}'))]
        )
        with self.assertRaises(ValueError):
            judge.evaluate(question="q", system_answer=None, gold_answer={}, rounding_decimals=2)


class RejudgeTests(unittest.TestCase):
    def test_judge_failure_is_retried_without_changing_system_answer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            item = {"id": "Q1", "question": "q", "answer": {"value": 1, "unit": "%"}}
            dataset = root / "dataset.json"
            dataset.write_text(json.dumps({"items": [item]}), encoding="utf-8")
            source = root / "source.jsonl"
            source.write_text(json.dumps({
                "id": "Q1", "question": "q", "gold_answer": item["answer"],
                "status": "completed", "answer": "original answer",
            }) + "\n", encoding="utf-8")
            args = argparse.Namespace(dataset=dataset, output=root / "judged.jsonl", system=None, limit=None)
            judge = Mock(model="test", provider="test", max_tokens=500)
            judge.evaluate.side_effect = [RuntimeError("unavailable"), {"correct": True, "reason": "match"}]
            with patch.object(rejudge_benchmarks, "SOURCES", {"django": (source, "answer")}), patch.object(
                rejudge_benchmarks, "LLMJudge", return_value=judge
            ):
                self.assertEqual(rejudge_benchmarks.run(args), 1)
                self.assertEqual(rejudge_benchmarks.run(args), 0)
            records = rejudge_benchmarks.read_jsonl(args.output)
            self.assertEqual([r["status"] for r in records], ["evaluation_failed", "completed"])
            self.assertEqual(records[-1]["system_answer"], "original answer")

    def test_four_systems_resume_and_preserve_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            item = {"id": "Q1", "question": "q", "answer": {"value": 1, "unit": "%"}}
            dataset = root / "dataset.json"
            dataset.write_text(json.dumps({"items": [item]}), encoding="utf-8")
            sources = {}
            for name, field in (("vietfin", "system_answer"), ("docagent", "reviewer_response"),
                                ("django", "answer"), ("finlong", "answer")):
                path = root / (name + ".jsonl")
                record = {"id": "Q1", "question": "q", "gold_answer": item["answer"],
                          "status": "failed" if name == "docagent" else "completed",
                          field: None if name == "vietfin" else "answer"}
                path.write_text(json.dumps(record) + "\n", encoding="utf-8")
                sources[name] = (path, field)
            originals = {name: path.read_bytes() for name, (path, _) in sources.items()}
            args = argparse.Namespace(dataset=dataset, output=root / "judged.jsonl", system=None, limit=None)
            judge = Mock(model="test", provider="test", max_tokens=500)
            judge.evaluate.return_value = {"correct": False, "reason": "test"}
            with patch.object(rejudge_benchmarks, "SOURCES", sources), patch.object(
                rejudge_benchmarks, "LLMJudge", return_value=judge
            ):
                self.assertEqual(rejudge_benchmarks.run(args), 0)
                self.assertEqual(judge.evaluate.call_count, 3)
                self.assertEqual(rejudge_benchmarks.run(args), 0)
                self.assertEqual(judge.evaluate.call_count, 3)
                self.assertEqual(len(rejudge_benchmarks.read_jsonl(args.output)), 4)
                for name, (path, _) in sources.items():
                    self.assertEqual(path.read_bytes(), originals[name])
                sources["vietfin"][0].write_text(sources["vietfin"][0].read_text() + "\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "different inputs"):
                    rejudge_benchmarks.run(args)


if __name__ == "__main__":
    unittest.main()
