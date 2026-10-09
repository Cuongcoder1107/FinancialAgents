"""Offline tests for the reviewer agent contract."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch


TEST_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TEST_DIR))

from agents.reviewer.agent import ReviewerAgentError, review_financial_answer


EVIDENCE = [
    {
        "evidence_id": "ev-1",
        "raw_text": "Doanh thu thuần năm 2025 là 100 tỷ đồng.",
        "source": "AAA_2025.txt",
        "company_code": "AAA",
        "report_year": 2025,
        "reporting_period": "cả năm",
        "report_type": "hợp nhất",
        "page_start": 10,
        "page_end": 10,
    }
]

ANSWER = {
    "status": "calculated",
    "metric": "net revenue",
    "formula": "reported value",
    "tool_name": None,
    "arguments": {"net_revenue": 100},
    "result": 100,
    "result_unit": "tỷ đồng",
    "citations": [{"argument_name": "net_revenue", "evidence_id": "ev-1", "quote": "100 tỷ đồng"}],
}


class ReviewerAgentTests(unittest.TestCase):
    @patch(
        "agents.reviewer.agent.chat_json",
        return_value={
            "verdict": "accept",
            "findings": [],
            "approved_result_ids": ["calc-1"],
            "summary": "Kết quả có đủ evidence và có thể chấp nhận.",
        },
    )
    def test_accepts_valid_review(self, chat_json: object) -> None:
        result = review_financial_answer(
            "Doanh thu AAA năm 2025 là bao nhiêu?",
            ANSWER,
            EVIDENCE,
            tool_trace={"calculation_id": "calc-1"},
        )

        self.assertEqual(result["verdict"], "accept")
        self.assertEqual(result["approved_result_ids"], ["calc-1"])
        chat_json.assert_called_once()

    @patch(
        "agents.reviewer.agent.chat_json",
        return_value={
            "verdict": "revise",
            "findings": [
                {
                    "category": "missing_evidence",
                    "severity": "blocking",
                    "description": "Thiếu evidence cho tổng tài sản đầu kỳ.",
                    "evidence_ids": ["ev-1"],
                    "action": "query_more",
                }
            ],
            "approved_result_ids": [],
            "summary": "Cần truy vấn bổ sung trước khi duyệt.",
        },
    )
    def test_revise_routes_query_more(self, _: object) -> None:
        result = review_financial_answer("Tính ROA AAA năm 2025", ANSWER, EVIDENCE)

        self.assertEqual(result["verdict"], "revise")
        self.assertEqual(result["findings"][0]["action"], "query_more")

    @patch(
        "agents.reviewer.agent.chat_json",
        return_value={
            "verdict": "revise",
            "findings": [
                {
                    "category": "wrong_scope",
                    "severity": "blocking",
                    "description": "Evidence không thuộc scope được hỏi.",
                    "evidence_ids": ["ev-missing"],
                    "action": "query_more",
                }
            ],
            "approved_result_ids": [],
            "summary": "Scope chưa đúng.",
        },
    )
    def test_rejects_unknown_evidence_id(self, _: object) -> None:
        with self.assertRaises(ReviewerAgentError):
            review_financial_answer("Doanh thu AAA năm 2025", ANSWER, EVIDENCE)

    def test_no_evidence_returns_blocked_without_llm(self) -> None:
        result = review_financial_answer("Doanh thu AAA năm 2025", ANSWER, [])

        self.assertEqual(result["verdict"], "blocked")
        self.assertEqual(result["findings"][0]["action"], "query_more")


if __name__ == "__main__":
    unittest.main()
