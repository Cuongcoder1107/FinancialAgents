"""Tests for deterministic and semantic checks in the Reviewer graph."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR))

from langgraph_agents.reviewer.graph import build_reviewer_graph  # noqa: E402
from langgraph_agents.solving import run_log  # noqa: E402


class FakeReviewerLLM:
    def __init__(self, response=None):
        self.response = response or {"decision": "approved", "findings": []}
        self.calls = []

    def invoke(self, messages):
        self.calls.append(json.loads(messages[1].content))
        return AIMessage(content=json.dumps(self.response, ensure_ascii=False))


def reviewer_input(*, value=2.0, citation_id="assets"):
    entity = {
        "company_code": "AAA",
        "report_year": 2024,
        "reporting_period": "cả năm",
        "report_type": "hợp nhất",
    }
    operands = [
        {"name": "current_assets", "search_terms": ["tài sản ngắn hạn"]},
        {"name": "current_liabilities", "search_terms": ["nợ ngắn hạn"]},
    ]
    evidence_groups = [
        {
            "operand_name": "current_assets",
            "chunks": [
                {"chunk_id": "assets", **entity, "text": "Tài sản ngắn hạn 100"}
            ],
        },
        {
            "operand_name": "current_liabilities",
            "chunks": [
                {"chunk_id": "liabilities", **entity, "text": "Nợ ngắn hạn 50"}
            ],
        },
    ]
    return {
        "question": "Tính hệ số thanh toán hiện hành AAA năm 2024",
        "entity_index": 0,
        "entity": entity,
        "entity_plan": {
            "intent": "calculate",
            "formula_plan": {
                "tool_name": "calculate_current_ratio",
                "operands": operands,
            },
        },
        "retrieval_result": {
            "status": "retrieved",
            "entity_index": 0,
            "evidence_groups": evidence_groups,
        },
        "solving_result": {
            "status": "calculated",
            "value": value,
            "unit": "lần",
            "calculator_inputs": {"current_assets": 100.0, "current_liabilities": 50.0},
            "citations": [
                {"operand_name": "current_assets", "evidence_id": "assets"},
                {"operand_name": "current_liabilities", "evidence_id": "liabilities"},
            ],
        },
        "generated_answer": {
            "answer": "Hệ số thanh toán hiện hành là 2.0000 lần.",
            "citations": [
                {"evidence_id": citation_id},
                {"evidence_id": "liabilities"},
            ],
            "status": "generated",
        },
        "review_round": 0,
        "max_retrieval_rounds": 2,
    }


class ReviewerGraphTests(unittest.TestCase):
    def setUp(self):
        self._log_temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._log_temp_dir.cleanup)
        self._log_path_patch = patch.object(
            run_log, "LOG_FILE", Path(self._log_temp_dir.name) / "log.json"
        )
        self._log_path_patch.start()
        self.addCleanup(self._log_path_patch.stop)

    def test_approves_grounded_answer_after_semantic_review(self):
        llm = FakeReviewerLLM()

        result = build_reviewer_graph(llm=llm).invoke(reviewer_input())["result"]

        self.assertEqual(result["decision"], "approved")
        self.assertEqual(result["answer"], "Hệ số thanh toán hiện hành là 2.0000 lần.")
        self.assertEqual(len(llm.calls), 1)

    def test_rejects_miscalculation_without_calling_llm(self):
        llm = FakeReviewerLLM()

        result = build_reviewer_graph(llm=llm).invoke(reviewer_input(value=3.0))["result"]

        self.assertEqual(result["decision"], "rejected")
        self.assertEqual(result["findings"][0]["category"], "calculation_mismatch")
        self.assertIsNone(result["answer"])
        self.assertEqual(llm.calls, [])

    def test_rejects_answer_that_changes_calculated_value(self):
        payload = reviewer_input()
        payload["generated_answer"]["answer"] = "Hệ số thanh toán hiện hành là 3.0000 lần."
        llm = FakeReviewerLLM()

        result = build_reviewer_graph(llm=llm).invoke(payload)["result"]

        self.assertEqual(result["decision"], "rejected")
        self.assertEqual(result["findings"][0]["category"], "calculation_answer_mismatch")
        self.assertEqual(llm.calls, [])

    def test_requests_retrieval_for_invalid_citation(self):
        llm = FakeReviewerLLM()

        result = build_reviewer_graph(llm=llm).invoke(
            reviewer_input(citation_id="not-retrieved")
        )["result"]

        self.assertEqual(result["decision"], "needs_retrieval")
        self.assertEqual(result["findings"][0]["category"], "invalid_citation")
        self.assertEqual(llm.calls, [])

    def test_requests_retrieval_when_operand_citation_is_from_another_group(self):
        payload = reviewer_input()
        payload["solving_result"]["citations"][0]["evidence_id"] = "liabilities"
        llm = FakeReviewerLLM()

        result = build_reviewer_graph(llm=llm).invoke(payload)["result"]

        self.assertEqual(result["decision"], "needs_retrieval")
        self.assertEqual(result["findings"][0]["category"], "wrong_operand_citation")
        self.assertEqual(llm.calls, [])

    def test_returns_model_requested_supplemental_evidence(self):
        llm = FakeReviewerLLM(
            {
                "decision": "needs_retrieval",
                "findings": [
                    {
                        "category": "unsupported_claim",
                        "reason": "Cần thêm dữ liệu cho nợ ngắn hạn.",
                        "operand_name": "current_liabilities",
                        "required_search_terms": ["nợ ngắn hạn cuối năm"],
                    }
                ],
            }
        )

        result = build_reviewer_graph(llm=llm).invoke(reviewer_input())["result"]

        self.assertEqual(result["decision"], "needs_retrieval")
        self.assertEqual(
            result["findings"][0]["required_search_terms"],
            ["nợ ngắn hạn cuối năm"],
        )
        self.assertIsNone(result["answer"])


if __name__ == "__main__":
    unittest.main()
