"""Unit tests for expansion agent wiring."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch


TEST_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TEST_DIR))

from agents.expansion.agent import expand_query


class ExpansionAgentTests(unittest.TestCase):
    @patch(
        "agents.expansion.agent._call_agent",
        return_value={
            "intent": "search",
            "entities": [
                {
                    "company_code": None,
                    "company_name": "Công ty Cổ phần Nhựa An Phát Xanh",
                    "report_year": 2024,
                    "reporting_period": "cả năm",
                    "report_type": None,
                    "key": {
                        "semantic_query": "doanh thu thuần",
                        "keywords": ["doanh thu thuần"],
                    },
                    "need_calculate": False,
                }
            ],
            "direct_response": None,
        },
    )
    @patch(
        "agents.expansion.agent.search_company_candidates",
        return_value=[
            {
                "company_code": "AAA",
                "company_name": "Công ty Cổ phần Nhựa An Phát Xanh",
            }
        ],
    )
    @patch(
        "agents.expansion.agent._resolve_company",
        return_value={
            "company_code": "AAA",
            "company_name": "Công ty Cổ phần Nhựa An Phát Xanh",
        },
    )
    def test_default_company_tools_are_wired_by_agent(
        self,
        resolve_company: object,
        search_company_candidates: object,
        _call_agent: object,
    ) -> None:
        result = expand_query("Doanh thu Nhựa An Phát Xanh năm 2024")

        self.assertEqual(result["entities"][0]["company_code"], "AAA")
        search_company_candidates.assert_called_once_with("Công ty Cổ phần Nhựa An Phát Xanh")
        resolve_company.assert_called_once()

    @patch(
        "agents.expansion.agent._call_agent",
        return_value={
            "intent": "search",
            "entities": [
                {
                    "company_code": "AAA",
                    "company_name": None,
                    "report_year": 2024,
                    "reporting_period": "cáº£ nÄƒm",
                    "report_type": None,
                    "key": {
                        "semantic_query": "doanh thu thuần",
                        "keywords": ["doanh thu thuần"],
                    },
                    "need_calculate": False,
                }
            ],
            "direct_response": None,
        },
    )
    def test_normalizes_mojibake_reporting_period(self, _call_agent: object) -> None:
        result = expand_query(
            "Doanh thu AAA năm 2024",
            company_by_code=None,
            company_candidates=None,
        )

        self.assertEqual(result["entities"][0]["reporting_period"], "cả năm")

    @patch(
        "agents.expansion.agent._call_agent",
        return_value={
            "intent": "calculate",
            "entities": [
                {
                    "company_code": "AAA",
                    "company_name": None,
                    "report_year": 2025,
                    "reporting_period": "cả năm",
                    "report_type": None,
                    "key": {
                        "semantic_query": "doanh thu",
                        "keywords": ["doanh thu"],
                    },
                    "need_calculate": True,
                },
                {
                    "company_code": None,
                    "company_name": None,
                    "report_year": 2025,
                    "reporting_period": "cả năm",
                    "report_type": None,
                    "key": {
                        "semantic_query": "doanh thu",
                        "keywords": ["doanh thu"],
                    },
                    "need_calculate": True,
                },
            ],
            "direct_response": None,
        },
    )
    def test_repairs_shorthand_company_mention(self, _call_agent: object) -> None:
        result = expand_query(
            "So sánh doanh thu của công ty AAA và công ty 32 trong năm 2025",
            company_by_code=None,
            company_candidates=None,
        )

        self.assertEqual(result["entities"][1]["company_code"], None)
        self.assertEqual(result["entities"][1]["company_name"], "công ty 32")


    @patch(
        "agents.expansion.agent._call_agent",
        return_value={
            "entities": [
                {
                    "company_code": "AAA",
                    "company_name": None,
                    "report_year": 2024,
                    "reporting_period": "cả năm",
                    "report_type": "hợp nhất",
                }
            ],
            "direct_response": None,
        },
    )
    @patch(
        "agents.expansion.agent._call_entity_planning_agent",
        return_value={
            "intent": "calculate",
            "metric_key": "roe",
            "search_focus": "lợi nhuận sau thuế và vốn chủ sở hữu",
            "keywords": ["ROE"],
            "reason": "Người dùng yêu cầu tính ROE.",
        },
    )
    def test_entity_planning_uses_formula_registry(
        self,
        _call_entity_planning_agent: object,
        _call_agent: object,
    ) -> None:
        result = expand_query(
            "Tính ROE của AAA năm 2024 trong báo cáo hợp nhất",
            company_by_code=None,
            company_candidates=None,
        )

        self.assertEqual(result["intent"], "calculate")
        self.assertEqual(result["entities"][0]["need_calculate"], True)
        self.assertIn("lợi nhuận sau thuế", result["entities"][0]["key"]["keywords"])
        self.assertEqual(result["entity_plans"][0]["formula_plan"]["metric"], "roe")
        self.assertEqual(result["entity_plans"][0]["formula_plan"]["tool_name"], "calculate_roe")


if __name__ == "__main__":
    unittest.main()
