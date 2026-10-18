"""Tests for deterministic Reviewer validation steps."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR))

from langgraph_agents.reviewer.graph import build_reviewer_graph  # noqa: E402
from langgraph_agents.reviewer.validators import ReviewerError  # noqa: E402
from langgraph_agents.solving import run_log  # noqa: E402


def reviewer_input(
    *,
    year: int = 2024,
    citation_id: str = "chunk-1",
    citations: list[dict[str, str]] | None = None,
) -> dict:
    entity = {
        "company_code": "AAA",
        "report_year": 2024,
        "reporting_period": "cả năm",
        "report_type": "hợp nhất",
    }
    chunk = {
        "chunk_id": "chunk-1",
        "company_code": "AAA",
        "company_name": "Công ty AAA",
        "report_year": year,
        "reporting_period": "annual",
        "report_type": "consolidated",
        "text": "Evidence text.",
    }
    return {
        "question": "Doanh thu AAA năm 2024 là bao nhiêu?",
        "entity_index": 0,
        "entity": entity,
        "entity_plan": {"intent": "search", "retrieval_plan": {}},
        "retrieval_result": {
            "entity_index": 0,
            "status": "retrieved",
            "entity": {
                "company_code": "AAA",
                "company_name": "Công ty AAA",
                "report_year": 2024,
                "reporting_period": "annual",
                "report_type": "consolidated",
            },
            "evidence_groups": [{"chunks": [chunk]}],
        },
        "generated_answer": {
            "entity_index": 0,
            "answer": "Doanh thu là 100 VND.",
            "citations": citations if citations is not None else [{"evidence_id": citation_id}],
        },
        "solving_result": None,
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

    def test_passes_when_citation_exists_and_scope_matches(self):
        result = build_reviewer_graph().invoke(reviewer_input())["result"]

        self.assertEqual(result["status"], "passed_step_3")
        self.assertEqual(result["answer"], "Doanh thu là 100 VND.")
        self.assertEqual(result["findings"], [])

    def test_rejects_citation_that_does_not_reference_retrieved_evidence(self):
        result = build_reviewer_graph().invoke(
            reviewer_input(citation_id="not-retrieved")
        )["result"]

        self.assertEqual(result["status"], "rejected")
        self.assertIsNone(result["answer"])
        self.assertEqual(result["findings"][0]["category"], "invalid_citation")
        self.assertEqual(result["findings"][0]["evidence_id"], "not-retrieved")

    def test_rejects_cited_chunk_with_different_report_year(self):
        result = build_reviewer_graph().invoke(reviewer_input(year=2023))["result"]

        self.assertEqual(result["status"], "rejected")
        finding = next(
            item for item in result["findings"] if item["category"] == "scope_mismatch"
        )
        self.assertEqual(finding["field"], "report_year")
        self.assertEqual(finding["expected"], 2024)
        self.assertEqual(finding["actual"], 2023)
        self.assertEqual(finding["evidence_id"], "chunk-1")

    def test_rejects_mismatched_company_period_or_report_type(self):
        mismatches = (
            ("company_code", "BBB"),
            ("reporting_period", "Q1"),
            ("report_type", "riêng lẻ"),
        )
        for field, actual in mismatches:
            with self.subTest(field=field):
                payload = reviewer_input()
                payload["retrieval_result"]["evidence_groups"][0]["chunks"][0][field] = actual

                result = build_reviewer_graph().invoke(payload)["result"]

                finding = next(
                    item
                    for item in result["findings"]
                    if item["category"] == "scope_mismatch"
                    and item.get("evidence_id") == "chunk-1"
                )
                self.assertEqual(finding["field"], field)
                self.assertEqual(finding["actual"], actual)
                self.assertEqual(result["status"], "rejected")

    def test_rejects_retrieval_entity_with_mismatched_scope(self):
        payload = reviewer_input()
        payload["retrieval_result"]["entity"]["report_year"] = 2023

        result = build_reviewer_graph().invoke(payload)["result"]

        finding = next(
            item
            for item in result["findings"]
            if item["category"] == "scope_mismatch"
            and item.get("field") == "report_year"
        )
        self.assertEqual(finding["actual"], 2023)
        self.assertNotIn("evidence_id", finding)

    def test_rejects_when_scope_metadata_cannot_be_verified(self):
        payload = reviewer_input()
        del payload["retrieval_result"]["evidence_groups"][0]["chunks"][0]["report_type"]

        result = build_reviewer_graph().invoke(payload)["result"]

        self.assertEqual(result["status"], "rejected")
        finding = next(
            item
            for item in result["findings"]
            if item["category"] == "scope_unverifiable"
            and item["field"] == "report_type"
        )
        self.assertIsNone(finding["actual"])
        self.assertEqual(finding["evidence_id"], "chunk-1")

    def test_rejects_when_answer_has_no_citations(self):
        result = build_reviewer_graph().invoke(
            reviewer_input(citations=[])
        )["result"]

        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["findings"][0]["category"], "missing_citation")

    def test_rejects_when_retrieval_has_no_evidence(self):
        payload = reviewer_input()
        payload["retrieval_result"]["evidence_groups"] = []
        payload["generated_answer"]["citations"] = []

        result = build_reviewer_graph().invoke(payload)["result"]

        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["findings"][0]["category"], "insufficient_evidence")

    def test_rejects_needs_evidence_retrieval_status(self):
        payload = reviewer_input()
        payload["retrieval_result"]["status"] = "needs_evidence"

        result = build_reviewer_graph().invoke(payload)["result"]

        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["findings"][0]["category"], "insufficient_evidence")

    def test_accepts_same_chunk_id_repeated_across_evidence_groups(self):
        payload = reviewer_input()
        duplicated_chunk = dict(
            payload["retrieval_result"]["evidence_groups"][0]["chunks"][0]
        )
        payload["retrieval_result"]["evidence_groups"].append(
            {"operand_name": "another_operand", "chunks": [duplicated_chunk]}
        )

        result = build_reviewer_graph().invoke(payload)["result"]

        self.assertEqual(result["status"], "passed_step_3")

    def test_rejects_citation_when_duplicate_chunk_ids_have_conflicting_scope(self):
        payload = reviewer_input()
        conflicting_chunk = dict(
            payload["retrieval_result"]["evidence_groups"][0]["chunks"][0]
        )
        conflicting_chunk["report_year"] = 2023
        payload["retrieval_result"]["evidence_groups"].append({"chunks": [conflicting_chunk]})

        result = build_reviewer_graph().invoke(payload)["result"]

        self.assertEqual(result["status"], "rejected")
        self.assertIn(
            "ambiguous_evidence_metadata",
            [item["category"] for item in result["findings"]],
        )

    def test_rejects_generated_answer_for_another_entity(self):
        payload = reviewer_input()
        payload["generated_answer"]["entity_index"] = 1

        with self.assertRaises(ReviewerError):
            build_reviewer_graph().invoke(payload)

    def test_compares_company_name_when_entity_has_no_company_code(self):
        payload = reviewer_input()
        payload["entity"].pop("company_code")
        payload["entity"]["company_name"] = "Công ty AAA"
        payload["retrieval_result"]["entity"].pop("company_code")
        payload["retrieval_result"]["entity"]["company_name"] = "  CÔNG TY   AAA "
        chunk = payload["retrieval_result"]["evidence_groups"][0]["chunks"][0]
        chunk.pop("company_code")
        chunk["company_name"] = "Công ty AAA"

        result = build_reviewer_graph().invoke(payload)["result"]

        self.assertEqual(result["status"], "passed_step_3")

    def test_rejects_company_name_mismatch_when_entity_has_no_company_code(self):
        payload = reviewer_input()
        payload["entity"].pop("company_code")
        payload["entity"]["company_name"] = "Công ty AAA"
        payload["retrieval_result"]["entity"].pop("company_code")
        payload["retrieval_result"]["entity"]["company_name"] = "Công ty BBB"
        chunk = payload["retrieval_result"]["evidence_groups"][0]["chunks"][0]
        chunk.pop("company_code")
        chunk["company_name"] = "Công ty BBB"

        result = build_reviewer_graph().invoke(payload)["result"]

        findings = [
            finding
            for finding in result["findings"]
            if finding["category"] == "scope_mismatch"
            and finding["field"] == "company_name"
        ]
        self.assertTrue(findings)
        self.assertEqual(findings[0]["expected"], "công ty aaa")
        self.assertEqual(findings[0]["actual"], "công ty bbb")

    def test_reports_unverifiable_company_name_when_metadata_is_missing(self):
        payload = reviewer_input()
        payload["entity"].pop("company_code")
        payload["entity"]["company_name"] = "Công ty AAA"
        payload["retrieval_result"]["entity"].pop("company_code")
        payload["retrieval_result"]["entity"].pop("company_name", None)
        chunk = payload["retrieval_result"]["evidence_groups"][0]["chunks"][0]
        chunk.pop("company_code")
        chunk.pop("company_name", None)

        result = build_reviewer_graph().invoke(payload)["result"]

        findings = [
            finding
            for finding in result["findings"]
            if finding["category"] == "scope_unverifiable"
            and finding["field"] == "company_name"
        ]
        self.assertTrue(findings)
        self.assertIsNone(findings[0]["actual"])

    def test_calculated_result_passes_when_operand_citation_matches_answer_and_evidence(self):
        payload = reviewer_input()
        payload["entity_plan"] = {
            "intent": "calculate",
            "formula_plan": {
                "tool_name": "calculate_net_margin",
                "result_unit": "%",
                "operands": [{"name": "net_income"}, {"name": "net_revenue"}],
            },
        }
        net_income_chunk = payload["retrieval_result"]["evidence_groups"][0]["chunks"][0]
        net_income_chunk["chunk_id"] = "net-income-chunk"
        net_revenue_chunk = dict(net_income_chunk)
        net_revenue_chunk["chunk_id"] = "net-revenue-chunk"
        payload["retrieval_result"]["evidence_groups"] = [
            {"purpose": "operand", "operand_name": "net_income", "chunks": [net_income_chunk]},
            {"purpose": "operand", "operand_name": "net_revenue", "chunks": [net_revenue_chunk]},
        ]
        payload["generated_answer"]["answer"] = "Biên lợi nhuận ròng đạt 10.00%."
        payload["generated_answer"]["citations"] = [
            {"evidence_id": "net-income-chunk"},
            {"evidence_id": "net-revenue-chunk"},
        ]
        payload["solving_result"] = {
            "entity_index": 0,
            "status": "calculated",
            "value": 10.0,
            "unit": "%",
            "calculator_inputs": {"net_income": 10, "net_revenue": 100},
            "citations": [
                {"operand_name": "net_income", "evidence_id": "net-income-chunk"},
                {"operand_name": "net_revenue", "evidence_id": "net-revenue-chunk"},
            ],
        }

        result = build_reviewer_graph().invoke(payload)["result"]

        self.assertEqual(result["status"], "passed_step_3")
        self.assertEqual(result["findings"], [])

    def test_rejects_when_recorded_result_differs_from_recalculation(self):
        payload = reviewer_input()
        payload["entity_plan"] = {
            "intent": "calculate",
            "formula_plan": {
                "tool_name": "calculate_net_margin",
                "result_unit": "%",
                "operands": [{"name": "net_income"}, {"name": "net_revenue"}],
            },
        }
        chunk = payload["retrieval_result"]["evidence_groups"][0]["chunks"][0]
        chunk["chunk_id"] = "net-income-chunk"
        other_chunk = dict(chunk)
        other_chunk["chunk_id"] = "net-revenue-chunk"
        payload["retrieval_result"]["evidence_groups"] = [
            {"purpose": "operand", "operand_name": "net_income", "chunks": [chunk]},
            {"purpose": "operand", "operand_name": "net_revenue", "chunks": [other_chunk]},
        ]
        payload["generated_answer"]["answer"] = "Kết quả là 9.00%."
        payload["generated_answer"]["citations"] = [
            {"evidence_id": "net-income-chunk"},
            {"evidence_id": "net-revenue-chunk"},
        ]
        payload["solving_result"] = {
            "entity_index": 0,
            "status": "calculated",
            "value": 9.0,
            "unit": "%",
            "calculator_inputs": {"net_income": 10, "net_revenue": 100},
            "citations": [
                {"operand_name": "net_income", "evidence_id": "net-income-chunk"},
                {"operand_name": "net_revenue", "evidence_id": "net-revenue-chunk"},
            ],
        }

        result = build_reviewer_graph().invoke(payload)["result"]

        self.assertEqual(result["status"], "rejected")
        mismatch = next(
            item
            for item in result["findings"]
            if item["category"] == "calculation_result_mismatch"
        )
        self.assertEqual(mismatch["expected"], 10.0)
        self.assertEqual(mismatch["actual"], 9.0)

    def test_rejects_answer_that_does_not_state_recalculated_result(self):
        payload = reviewer_input()
        payload["entity_plan"] = {
            "intent": "calculate",
            "formula_plan": {
                "tool_name": "calculate_net_margin",
                "result_unit": "%",
                "operands": [{"name": "net_income"}, {"name": "net_revenue"}],
            },
        }
        chunk = payload["retrieval_result"]["evidence_groups"][0]["chunks"][0]
        chunk["chunk_id"] = "net-income-chunk"
        other_chunk = dict(chunk)
        other_chunk["chunk_id"] = "net-revenue-chunk"
        payload["retrieval_result"]["evidence_groups"] = [
            {"purpose": "operand", "operand_name": "net_income", "chunks": [chunk]},
            {"purpose": "operand", "operand_name": "net_revenue", "chunks": [other_chunk]},
        ]
        payload["generated_answer"]["answer"] = "Biên lợi nhuận ròng đạt 9.00%."
        payload["generated_answer"]["citations"] = [
            {"evidence_id": "net-income-chunk"},
            {"evidence_id": "net-revenue-chunk"},
        ]
        payload["solving_result"] = {
            "entity_index": 0,
            "status": "calculated",
            "value": 10.0,
            "unit": "%",
            "calculator_inputs": {"net_income": 10, "net_revenue": 100},
            "citations": [
                {"operand_name": "net_income", "evidence_id": "net-income-chunk"},
                {"operand_name": "net_revenue", "evidence_id": "net-revenue-chunk"},
            ],
        }

        result = build_reviewer_graph().invoke(payload)["result"]

        self.assertEqual(result["status"], "rejected")
        finding = next(
            item
            for item in result["findings"]
            if item["category"] == "answer_calculation_mismatch"
        )
        self.assertEqual(finding["expected"], "10.00%")

    def test_rejects_calculation_unit_mismatch(self):
        payload = reviewer_input()
        payload["entity_plan"] = {
            "intent": "calculate",
            "formula_plan": {
                "tool_name": "calculate_net_margin",
                "result_unit": "%",
                "operands": [{"name": "net_income"}, {"name": "net_revenue"}],
            },
        }
        chunk = payload["retrieval_result"]["evidence_groups"][0]["chunks"][0]
        chunk["chunk_id"] = "net-income-chunk"
        other_chunk = dict(chunk)
        other_chunk["chunk_id"] = "net-revenue-chunk"
        payload["retrieval_result"]["evidence_groups"] = [
            {"purpose": "operand", "operand_name": "net_income", "chunks": [chunk]},
            {"purpose": "operand", "operand_name": "net_revenue", "chunks": [other_chunk]},
        ]
        payload["generated_answer"]["answer"] = "Kết quả là 10.0000 lần."
        payload["generated_answer"]["citations"] = [
            {"evidence_id": "net-income-chunk"},
            {"evidence_id": "net-revenue-chunk"},
        ]
        payload["solving_result"] = {
            "entity_index": 0,
            "status": "calculated",
            "value": 10.0,
            "unit": "lần",
            "calculator_inputs": {"net_income": 10, "net_revenue": 100},
            "citations": [
                {"operand_name": "net_income", "evidence_id": "net-income-chunk"},
                {"operand_name": "net_revenue", "evidence_id": "net-revenue-chunk"},
            ],
        }

        result = build_reviewer_graph().invoke(payload)["result"]

        self.assertEqual(result["status"], "rejected")
        finding = next(
            item
            for item in result["findings"]
            if item["category"] == "calculation_unit_mismatch"
        )
        self.assertEqual(finding["expected"], "%")
        self.assertEqual(finding["actual"], "lần")

    def test_rejects_answer_that_also_states_a_contradictory_result(self):
        payload = reviewer_input()
        payload["entity_plan"] = {
            "intent": "calculate",
            "formula_plan": {
                "tool_name": "calculate_net_margin",
                "result_unit": "%",
                "operands": [{"name": "net_income"}, {"name": "net_revenue"}],
            },
        }
        chunk = payload["retrieval_result"]["evidence_groups"][0]["chunks"][0]
        chunk["chunk_id"] = "net-income-chunk"
        other_chunk = dict(chunk)
        other_chunk["chunk_id"] = "net-revenue-chunk"
        payload["retrieval_result"]["evidence_groups"] = [
            {"purpose": "operand", "operand_name": "net_income", "chunks": [chunk]},
            {"purpose": "operand", "operand_name": "net_revenue", "chunks": [other_chunk]},
        ]
        payload["generated_answer"]["answer"] = (
            "Kết quả là 10.00%, nhưng thực tế bằng 9.00%."
        )
        payload["generated_answer"]["citations"] = [
            {"evidence_id": "net-income-chunk"},
            {"evidence_id": "net-revenue-chunk"},
        ]
        payload["solving_result"] = {
            "entity_index": 0,
            "status": "calculated",
            "value": 10.0,
            "unit": "%",
            "calculator_inputs": {"net_income": 10, "net_revenue": 100},
            "citations": [
                {"operand_name": "net_income", "evidence_id": "net-income-chunk"},
                {"operand_name": "net_revenue", "evidence_id": "net-revenue-chunk"},
            ],
        }

        result = build_reviewer_graph().invoke(payload)["result"]

        self.assertEqual(result["status"], "rejected")
        finding = next(
            item
            for item in result["findings"]
            if item["category"] == "contradictory_calculation_result"
        )
        self.assertEqual(finding["expected"], "10.00%")
        self.assertEqual(finding["actual"], "9.00%")

    def test_rejects_operand_citation_not_present_in_retrieved_evidence(self):
        payload = reviewer_input()
        payload["entity_plan"] = {
            "intent": "calculate",
            "formula_plan": {"operands": [{"name": "net_income"}]},
        }
        payload["solving_result"] = {
            "entity_index": 0,
            "status": "calculated",
            "citations": [
                {"operand_name": "net_income", "evidence_id": "not-retrieved"}
            ],
        }

        result = build_reviewer_graph().invoke(payload)["result"]

        self.assertEqual(result["status"], "rejected")
        finding = next(
            item
            for item in result["findings"]
            if item["category"] == "invalid_operand_citation"
        )
        self.assertEqual(finding["evidence_id"], "not-retrieved")

    def test_rejects_operand_evidence_not_in_generated_answer_citations(self):
        payload = reviewer_input()
        operand_chunk = dict(
            payload["retrieval_result"]["evidence_groups"][0]["chunks"][0]
        )
        operand_chunk["chunk_id"] = "operand-chunk"
        payload["retrieval_result"]["evidence_groups"].append({"chunks": [operand_chunk]})
        payload["entity_plan"] = {
            "intent": "calculate",
            "formula_plan": {"operands": [{"name": "net_income"}]},
        }
        payload["retrieval_result"]["evidence_groups"][0].update(
            {"purpose": "operand", "operand_name": "net_income"}
        )
        payload["solving_result"] = {
            "entity_index": 0,
            "status": "calculated",
            "citations": [
                {"operand_name": "net_income", "evidence_id": "operand-chunk"}
            ],
        }

        result = build_reviewer_graph().invoke(payload)["result"]

        self.assertEqual(result["status"], "rejected")
        finding = next(
            item
            for item in result["findings"]
            if item["category"] == "operand_citation_not_in_answer"
        )
        self.assertEqual(finding["evidence_id"], "operand-chunk")

    def test_rejects_operand_citation_from_another_operand_group(self):
        payload = reviewer_input(
            citations=[
                {"evidence_id": "net-income-chunk"},
                {"evidence_id": "equity-chunk"},
            ]
        )
        net_income_chunk = payload["retrieval_result"]["evidence_groups"][0]["chunks"][0]
        net_income_chunk["chunk_id"] = "net-income-chunk"
        equity_chunk = dict(net_income_chunk)
        equity_chunk["chunk_id"] = "equity-chunk"
        payload["retrieval_result"]["evidence_groups"] = [
            {
                "purpose": "operand",
                "operand_name": "net_income",
                "chunks": [net_income_chunk],
            },
            {
                "purpose": "operand",
                "operand_name": "equity",
                "chunks": [equity_chunk],
            },
        ]
        payload["entity_plan"] = {
            "intent": "calculate",
            "formula_plan": {
                "operands": [{"name": "net_income"}, {"name": "equity"}]
            },
        }
        payload["solving_result"] = {
            "entity_index": 0,
            "status": "calculated",
            "citations": [
                {"operand_name": "net_income", "evidence_id": "equity-chunk"},
                {"operand_name": "equity", "evidence_id": "net-income-chunk"},
            ],
        }

        result = build_reviewer_graph().invoke(payload)["result"]

        self.assertEqual(result["status"], "rejected")
        self.assertEqual(
            [finding["category"] for finding in result["findings"]].count(
                "operand_evidence_mismatch"
            ),
            2,
        )

    def test_rejects_missing_operand_citation_for_calculated_result(self):
        payload = reviewer_input()
        payload["entity_plan"] = {
            "intent": "calculate",
            "formula_plan": {"operands": [{"name": "net_income"}]},
        }
        payload["solving_result"] = {
            "entity_index": 0,
            "status": "calculated",
            "citations": [],
        }

        result = build_reviewer_graph().invoke(payload)["result"]

        self.assertEqual(result["status"], "rejected")
        self.assertIn(
            "missing_operand_citation",
            [item["category"] for item in result["findings"]],
        )

    def test_rejects_operand_citation_metadata_mismatch(self):
        payload = reviewer_input()
        payload["entity_plan"] = {
            "intent": "calculate",
            "formula_plan": {"operands": [{"name": "net_income"}]},
        }
        payload["retrieval_result"]["evidence_groups"][0].update(
            {"purpose": "operand", "operand_name": "net_income"}
        )
        payload["solving_result"] = {
            "entity_index": 0,
            "status": "calculated",
            "citations": [
                {
                    "operand_name": "net_income",
                    "evidence_id": "chunk-1",
                    "report_year": 2023,
                }
            ],
        }

        result = build_reviewer_graph().invoke(payload)["result"]

        self.assertEqual(result["status"], "rejected")
        finding = next(
            item
            for item in result["findings"]
            if item["category"] == "citation_metadata_mismatch"
        )
        self.assertEqual(finding["field"], "report_year")
        self.assertEqual(finding["expected"], 2024)
        self.assertEqual(finding["actual"], 2023)

    def test_rejects_generated_answer_citation_metadata_mismatch(self):
        payload = reviewer_input(
            citations=[{"evidence_id": "chunk-1", "report_year": 2023}]
        )

        result = build_reviewer_graph().invoke(payload)["result"]

        self.assertEqual(result["status"], "rejected")
        finding = next(
            item
            for item in result["findings"]
            if item["category"] == "citation_metadata_mismatch"
        )
        self.assertEqual(finding["citation_source"], "generated_answer.citations")
        self.assertEqual(finding["field"], "report_year")
        self.assertEqual(finding["expected"], 2024)
        self.assertEqual(finding["actual"], 2023)

    def test_does_not_require_all_operand_citations_when_calculation_needs_data(self):
        payload = reviewer_input()
        payload["entity_plan"] = {
            "intent": "calculate",
            "formula_plan": {
                "operands": [{"name": "net_income"}, {"name": "ending_equity"}]
            },
        }
        payload["retrieval_result"]["evidence_groups"][0].update(
            {"purpose": "operand", "operand_name": "net_income"}
        )
        payload["solving_result"] = {
            "entity_index": 0,
            "status": "needs_data",
            "citations": [
                {"operand_name": "net_income", "evidence_id": "chunk-1"}
            ],
        }

        result = build_reviewer_graph().invoke(payload)["result"]

        self.assertEqual(result["status"], "passed_step_3")
        self.assertEqual(result["findings"], [])

    def test_rejects_solving_result_for_another_entity(self):
        payload = reviewer_input()
        payload["solving_result"] = {
            "entity_index": 1,
            "status": "calculated",
            "citations": [],
        }

        with self.assertRaisesRegex(
            ReviewerError, "solving_result.entity_index does not match"
        ):
            build_reviewer_graph().invoke(payload)

    def test_raises_for_malformed_input(self):
        payload = reviewer_input()
        payload["retrieval_result"]["entity_index"] = 1

        with self.assertRaises(ReviewerError):
            build_reviewer_graph().invoke(payload)


if __name__ == "__main__":
    unittest.main()
