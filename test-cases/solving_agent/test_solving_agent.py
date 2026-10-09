"""Offline tests for the solving agent."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch


TEST_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TEST_DIR))

from agents.solving.agent import SolvingAgentError, solve_financial_question


class SolvingAgentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.evidence = [
            {
                "evidence_id": "ev-current-assets",
                "source": "A32_2017.txt",
                "company_code": "A32",
                "report_year": 2017,
                "reporting_period": "cả năm",
                "report_type": "riêng lẻ",
                "page_start": 6,
                "page_end": 6,
                "raw_text": "Tài sản ngắn hạn: 150.000.000 VND. Nợ ngắn hạn: 100.000.000 VND.",
            }
        ]

    def ready_plan(self) -> dict[str, object]:
        return {
            "status": "ready",
            "metric": "Hệ số thanh toán hiện hành",
            "formula": "Tài sản ngắn hạn / Nợ ngắn hạn",
            "tool_name": "calculate_current_ratio",
            "arguments": {"current_assets": 150000000, "current_liabilities": 100000000},
            "citations": [
                {
                    "argument_name": "current_assets",
                    "evidence_id": "ev-current-assets",
                    "quote": "Tài sản ngắn hạn: 150.000.000 VND",
                },
                {
                    "argument_name": "current_liabilities",
                    "evidence_id": "ev-current-assets",
                    "quote": "Nợ ngắn hạn: 100.000.000 VND",
                },
            ],
            "missing_fields": [],
            "explanation": "Đã tìm thấy đủ hai input trong bảng cân đối kế toán.",
        }

    @patch("agents.solving.agent.chat_json")
    def test_calculates_and_returns_source_citations(self, chat_json: object) -> None:
        chat_json.return_value = self.ready_plan()

        result = solve_financial_question(
            "Tính hệ số thanh toán hiện hành", self.evidence
        )

        self.assertEqual(result["status"], "calculated")
        self.assertEqual(result["result"], 1.5)
        self.assertEqual(result["result_unit"], "lần")
        self.assertEqual(len(result["citations"]), 2)
        self.assertEqual(result["citations"][0]["page_start"], 6)

    @patch("agents.solving.agent.chat_json")
    def test_missing_evidence_returns_needs_data_without_llm_call(self, chat_json: object) -> None:
        result = solve_financial_question("Tính ROA", [])

        self.assertEqual(result["status"], "needs_data")
        self.assertIn("retrieval evidence", result["missing_fields"])
        chat_json.assert_not_called()

    @patch("agents.solving.agent.chat_json")
    def test_returns_missing_financial_input_for_expansion(self, chat_json: object) -> None:
        chat_json.return_value = {
            "status": "needs_data",
            "metric": "ROA",
            "formula": "Lợi nhuận sau thuế / Tài sản bình quân x 100",
            "tool_name": None,
            "arguments": {},
            "citations": [],
            "missing_fields": ["Tổng tài sản đầu kỳ"],
            "explanation": "Evidence chưa có tổng tài sản đầu kỳ.",
        }

        result = solve_financial_question("Tính ROA", self.evidence)

        self.assertEqual(result["status"], "needs_data")
        self.assertEqual(result["missing_fields"], ["Tổng tài sản đầu kỳ"])
        self.assertIsNone(result["tool_name"])

    @patch("agents.solving.agent.chat_json")
    def test_rejects_quote_not_present_in_evidence(self, chat_json: object) -> None:
        plan = self.ready_plan()
        plan["citations"][0]["quote"] = "Tài sản ngắn hạn: 999.000 VND"
        chat_json.return_value = plan

        with self.assertRaises(SolvingAgentError):
            solve_financial_question("Tính hệ số thanh toán hiện hành", self.evidence)

    @patch("agents.solving.agent.chat_json")
    def test_returns_calculator_error_for_zero_denominator(self, chat_json: object) -> None:
        plan = self.ready_plan()
        plan["arguments"]["current_liabilities"] = 0
        plan["citations"][1]["quote"] = "Nợ ngắn hạn: 0 VND"
        self.evidence[0]["raw_text"] += " Nợ ngắn hạn: 0 VND."
        chat_json.return_value = plan

        result = solve_financial_question(
            "Tính hệ số thanh toán hiện hành", self.evidence
        )

        self.assertEqual(result["status"], "error")
        self.assertIsNone(result["result"])
        self.assertIn("zero denominator", result["error"])

    @patch("agents.solving.agent.chat_json")
    def test_accepts_vietnamese_unit_scaled_citations(self, chat_json: object) -> None:
        evidence = [
            {
                "evidence_id": "ev-roe",
                "raw_text": (
                    "Lợi nhuận sau thuế năm 2024 là 120 tỷ đồng. "
                    "Vốn chủ sở hữu đầu năm là 1.000 tỷ đồng. "
                    "Vốn chủ sở hữu cuối năm là 1.400 tỷ đồng."
                ),
            }
        ]
        chat_json.return_value = {
            "status": "ready",
            "metric": "ROE",
            "formula": "Lợi nhuận sau thuế / vốn chủ sở hữu bình quân x 100",
            "tool_name": "calculate_roe",
            "arguments": {
                "net_income": 120000000000,
                "beginning_equity": 1000000000000,
                "ending_equity": 1400000000000,
            },
            "citations": [
                {
                    "argument_name": "net_income",
                    "evidence_id": "ev-roe",
                    "quote": "Lợi nhuận sau thuế năm 2024 là 120 tỷ đồng",
                },
                {
                    "argument_name": "beginning_equity",
                    "evidence_id": "ev-roe",
                    "quote": "Vốn chủ sở hữu đầu năm là 1.000 tỷ đồng",
                },
                {
                    "argument_name": "ending_equity",
                    "evidence_id": "ev-roe",
                    "quote": "Vốn chủ sở hữu cuối năm là 1.400 tỷ đồng",
                },
            ],
            "missing_fields": [],
            "explanation": "Đã có đủ dữ liệu.",
        }

        result = solve_financial_question("Tính ROE của AAA năm 2024.", evidence)

        self.assertEqual(result["status"], "calculated")
        self.assertEqual(result["result"], 10.0)

    @patch("agents.solving.agent.chat_json")
    def test_accepts_table_evidence_when_quote_is_not_literal_substring(self, chat_json: object) -> None:
        evidence = [
            {
                "evidence_id": "ev-table",
                "raw_text": (
                    "<table><tr><td>Lợi nhuận sau thuế</td><td>120 tỷ đồng</td></tr>"
                    "<tr><td>Vốn chủ sở hữu đầu năm</td><td>1.000 tỷ đồng</td></tr>"
                    "<tr><td>Vốn chủ sở hữu cuối năm</td><td>1.400 tỷ đồng</td></tr></table>"
                ),
            }
        ]
        chat_json.return_value = {
            "status": "ready",
            "metric": "ROE",
            "formula": "Lợi nhuận sau thuế / vốn chủ sở hữu bình quân x 100",
            "tool_name": "calculate_roe",
            "arguments": {
                "net_income": 120000000000,
                "beginning_equity": 1000000000000,
                "ending_equity": 1400000000000,
            },
            "citations": [
                {
                    "argument_name": "net_income",
                    "evidence_id": "ev-table",
                    "quote": "Lợi nhuận sau thuế là 120 tỷ đồng",
                },
                {
                    "argument_name": "beginning_equity",
                    "evidence_id": "ev-table",
                    "quote": "Vốn chủ sở hữu đầu năm là 1.000 tỷ đồng",
                },
                {
                    "argument_name": "ending_equity",
                    "evidence_id": "ev-table",
                    "quote": "Vốn chủ sở hữu cuối năm là 1.400 tỷ đồng",
                },
            ],
            "missing_fields": [],
            "explanation": "Đã có đủ dữ liệu.",
        }

        result = solve_financial_question("Tính ROE của AAA năm 2024.", evidence)

        self.assertEqual(result["status"], "calculated")
        self.assertEqual(result["result"], 10.0)

if __name__ == "__main__":
    unittest.main()

