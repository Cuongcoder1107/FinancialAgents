"""Tests for the single-entity deterministic Reviewer graph."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR))

from langgraph_agents.reviewer.graph import build_reviewer_graph, review_entity  # noqa: E402
from langgraph_agents.reviewer.validators import ReviewerError  # noqa: E402
from langgraph_agents.solving import run_log  # noqa: E402


def _scoped_chunk(evidence_id: str, *, table_unit: str = "VND") -> dict:
    return {
        "chunk_id": evidence_id,
        "text": "Financial statement row",
        "source": "annual-report.pdf",
        "page_start": 1,
        "page_end": 1,
        "company_code": "VNM",
        "company_name": "Vinamilk",
        "report_year": 2023,
        "reporting_period": "annual",
        "report_type": "consolidated",
        "table_unit": table_unit,
    }


def search_payload() -> dict:
    entity = {
        "company_code": "VNM",
        "company_name": "Vinamilk",
        "report_year": 2023,
        "reporting_period": "annual",
        "report_type": "consolidated",
    }
    chunk = _scoped_chunk("search-evidence")
    return {
        "question": "Doanh thu năm 2023 là bao nhiêu?",
        "entity_index": 0,
        "entity": entity,
        "entity_plan": {"entity_index": 0, "intent": "search"},
        "retrieval_result": {
            "entity_index": 0,
            "status": "retrieved",
            "entity": dict(entity),
            "evidence_groups": [
                {"purpose": "query", "operand_name": None, "chunks": [chunk]}
            ],
            "missing_operands": [],
        },
        "draft_answer": {
            "entity_index": 0,
            "answer": "Báo cáo cung cấp thông tin doanh thu.",
            "citations": [{"evidence_id": "search-evidence"}],
            "status": "generated",
        },
    }


def calculate_payload(*, missing: set[str] | None = None) -> dict:
    missing = missing or set()
    entity = {
        "company_code": "VNM",
        "company_name": "Vinamilk",
        "report_year": 2023,
        "reporting_period": "annual",
        "report_type": "consolidated",
    }
    operand_values = {
        "net_income": "10",
        "beginning_equity": "80",
        "ending_equity": "120",
    }
    operand_names = list(operand_values)
    evidence_groups = []
    citations = []
    solving_citations = []
    for operand_name in operand_names:
        evidence_id = f"evidence-{operand_name}"
        chunks = [] if operand_name in missing else [_scoped_chunk(evidence_id)]
        evidence_groups.append(
            {"purpose": "operand", "operand_name": operand_name, "chunks": chunks}
        )
        if chunks:
            citations.append({"evidence_id": evidence_id})
            solving_citations.append(
                {"operand_name": operand_name, "evidence_id": evidence_id}
            )

    formula_plan = {
        "tool_name": "calculate_roe",
        "result_unit": "%",
        "operands": [
            {"name": "net_income", "description": "Lợi nhuận sau thuế"},
            {"name": "beginning_equity", "description": "Vốn chủ sở hữu đầu kỳ"},
            {"name": "ending_equity", "description": "Vốn chủ sở hữu cuối kỳ"},
        ],
    }
    solving_result = {
        "entity_index": 0,
        "status": "needs_data" if missing else "calculated",
        "value": None if missing else 10.0,
        "unit": "%",
        "operand_values": {
            name: value for name, value in operand_values.items() if name not in missing
        },
        "operand_units": {
            name: "VND" for name in operand_values if name not in missing
        },
        "calculator_inputs": {
            name: float(value) for name, value in operand_values.items() if name not in missing
        },
        "missing_operands": sorted(missing),
        "ambiguous_operands": [],
        "citations": solving_citations,
    }
    return {
        "question": "Tính ROE của Vinamilk năm 2023",
        "entity_index": 0,
        "entity": entity,
        "entity_plan": {
            "entity_index": 0,
            "intent": "calculate",
            "formula_plan": formula_plan,
        },
        "retrieval_result": {
            "entity_index": 0,
            "status": "needs_evidence" if missing else "retrieved",
            "entity": dict(entity),
            "evidence_groups": evidence_groups,
            "missing_operands": sorted(missing),
        },
        "solving_result": solving_result,
        "draft_answer": {
            "entity_index": 0,
            "answer": "ROE là 10.00%.",
            "citations": citations,
            "status": "generated" if not missing else "needs_data",
        },
    }


class ReviewerGraphTests(unittest.TestCase):
    def setUp(self) -> None:
        self._log_temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._log_temp_dir.cleanup)
        self._log_path_patch = patch.object(
            run_log, "LOG_FILE", Path(self._log_temp_dir.name) / "log.json"
        )
        self._log_path_patch.start()
        self.addCleanup(self._log_path_patch.stop)

    def test_approves_search_entity_with_scoped_citation(self) -> None:
        result = review_entity(**search_payload())

        self.assertEqual(result["decision"], "approved")
        self.assertEqual(result["issues"], [])
        self.assertEqual(
            result["approved_answer"],
            {
                "answer": "Báo cáo cung cấp thông tin doanh thu.",
                "citations": [{"evidence_id": "search-evidence"}],
            },
        )
        self.assertEqual(result["entity_index"], 0)

    def test_approves_calculation_after_unit_and_result_replay_checks(self) -> None:
        result = review_entity(**calculate_payload())

        self.assertEqual(result["decision"], "approved")
        self.assertEqual(result["issues"], [])
        self.assertEqual(
            result["approved_answer"],
            {
                "answer": "ROE là 10.00%.",
                "citations": [
                    {"evidence_id": "evidence-net_income"},
                    {"evidence_id": "evidence-beginning_equity"},
                    {"evidence_id": "evidence-ending_equity"},
                ],
            },
        )

    def test_missing_calculation_operand_produces_retry_with_search_hints(self) -> None:
        result = review_entity(**calculate_payload(missing={"ending_equity"}))

        self.assertEqual(result["decision"], "retry")
        issue = next(issue for issue in result["issues"] if issue["code"] == "missing_operand")
        self.assertEqual(issue["operand_name"], "ending_equity")
        self.assertEqual(issue["search_hints"], ["Vốn chủ sở hữu cuối kỳ"])
        self.assertIsNone(result["approved_answer"])

    def test_missing_operand_at_last_round_is_unresolved(self) -> None:
        payload = calculate_payload(missing={"ending_equity"})
        payload.update({"review_round": 2, "max_review_rounds": 2})

        result = review_entity(**payload)

        self.assertEqual(result["decision"], "unresolved")
        self.assertIsNone(result["approved_answer"])

    def test_empty_retrieval_result_requests_retry(self) -> None:
        payload = search_payload()
        payload["retrieval_result"]["status"] = "needs_evidence"
        payload["retrieval_result"]["evidence_groups"][0]["chunks"] = []
        payload["draft_answer"]["citations"] = []
        payload["draft_answer"]["status"] = "needs_evidence"

        result = review_entity(**payload)

        self.assertEqual(result["decision"], "retry")
        self.assertIn("evidence_unavailable", {issue["code"] for issue in result["issues"]})

    def test_search_with_wrong_period_is_retryable(self) -> None:
        payload = search_payload()
        payload["retrieval_result"]["evidence_groups"][0]["chunks"][0]["report_year"] = 2022

        result = review_entity(**payload)

        self.assertEqual(result["decision"], "retry")
        self.assertIn(
            "period_mismatch",
            {issue["category"] for issue in result["issues"]},
        )

    def test_citation_metadata_must_match_its_source_evidence(self) -> None:
        payload = search_payload()
        payload["draft_answer"]["citations"][0]["report_year"] = 2022

        result = review_entity(**payload)

        self.assertEqual(result["decision"], "unresolved")
        self.assertIn(
            "citation_metadata_mismatch",
            {issue["code"] for issue in result["issues"]},
        )

    def test_unknown_citation_is_not_approved(self) -> None:
        payload = search_payload()
        payload["draft_answer"]["citations"] = [{"evidence_id": "not-retrieved"}]

        result = review_entity(**payload)

        self.assertEqual(result["decision"], "unresolved")
        self.assertIn("invalid_citation", {issue["code"] for issue in result["issues"]})

    def test_calculation_result_mismatch_is_unresolved(self) -> None:
        payload = calculate_payload()
        payload["solving_result"]["value"] = 11.0

        result = review_entity(**payload)

        self.assertEqual(result["decision"], "unresolved")
        self.assertIn(
            "calculation_result_mismatch",
            {issue["code"] for issue in result["issues"]},
        )

    def test_ambiguous_operand_requests_retry_when_more_evidence_may_help(self) -> None:
        payload = calculate_payload()
        payload["solving_result"]["status"] = "ambiguous"
        payload["solving_result"]["ambiguous_operands"] = [
            {"operand_name": "net_income", "reason": "ambiguous source value"}
        ]
        payload["draft_answer"]["status"] = "ambiguous"

        result = review_entity(**payload)

        self.assertEqual(result["decision"], "retry")
        issue = next(issue for issue in result["issues"] if issue["code"] == "ambiguous_operand")
        self.assertTrue(issue["retryable"])
        self.assertEqual(issue["operand_name"], "net_income")
        self.assertEqual(issue["search_hints"], ["Lợi nhuận sau thuế"])

    def test_ambiguous_operand_at_last_round_is_unresolved(self) -> None:
        payload = calculate_payload()
        payload["solving_result"]["status"] = "ambiguous"
        payload["solving_result"]["ambiguous_operands"] = [
            {"operand_name": "net_income", "reason": "ambiguous source value"}
        ]
        payload["draft_answer"]["status"] = "ambiguous"
        payload.update({"review_round": 2, "max_review_rounds": 2})

        result = review_entity(**payload)

        self.assertEqual(result["decision"], "unresolved")

    def test_ambiguous_calculator_inputs_are_not_retried(self) -> None:
        payload = calculate_payload()
        payload["solving_result"]["status"] = "ambiguous"
        payload["solving_result"]["ambiguous_operands"] = [
            {"operand_name": "calculator_inputs", "reason": "unit normalization is ambiguous"}
        ]
        payload["draft_answer"]["status"] = "ambiguous"

        result = review_entity(**payload)

        self.assertEqual(result["decision"], "unresolved")
        issue = next(issue for issue in result["issues"] if issue["code"] == "solving_ambiguous")
        self.assertFalse(issue["retryable"])

    def test_solving_citation_must_belong_to_the_matching_operand_group(self) -> None:
        payload = calculate_payload()
        payload["solving_result"]["citations"][0]["evidence_id"] = "evidence-ending_equity"

        result = review_entity(**payload)

        self.assertEqual(result["decision"], "unresolved")
        self.assertIn("citation_wrong_operand", {issue["code"] for issue in result["issues"]})

    def test_non_retryable_issue_prevents_retry_even_with_missing_operand(self) -> None:
        payload = calculate_payload(missing={"ending_equity"})
        payload["solving_result"]["citations"][0]["evidence_id"] = "wrong-evidence"

        result = review_entity(**payload)

        self.assertEqual(result["decision"], "unresolved")
        self.assertIn("missing_operand", {issue["code"] for issue in result["issues"]})
        self.assertIn("citation_wrong_operand", {issue["code"] for issue in result["issues"]})

    def test_calculation_answer_must_include_replayed_result(self) -> None:
        payload = calculate_payload()
        payload["draft_answer"]["answer"] = "ROE năm 2023 là 11.00%."

        result = review_entity(**payload)

        self.assertEqual(result["decision"], "unresolved")
        self.assertIn("answer_result_mismatch", {issue["code"] for issue in result["issues"]})

    def test_mixed_currencies_are_reported_as_unit_mismatch(self) -> None:
        payload = calculate_payload()
        group = payload["retrieval_result"]["evidence_groups"][1]
        group["chunks"][0]["table_unit"] = "USD"
        payload["solving_result"]["operand_units"]["beginning_equity"] = "USD"

        result = review_entity(**payload)

        self.assertEqual(result["decision"], "unresolved")
        self.assertIn("incompatible_currencies", {issue["code"] for issue in result["issues"]})

    def test_result_unit_must_match_formula_plan(self) -> None:
        payload = calculate_payload()
        payload["solving_result"]["unit"] = "lần"

        result = review_entity(**payload)

        self.assertEqual(result["decision"], "unresolved")
        self.assertIn("result_unit_mismatch", {issue["code"] for issue in result["issues"]})

    def test_unsupported_calculator_is_not_retried_even_if_operand_is_missing(self) -> None:
        payload = calculate_payload(missing={"ending_equity"})
        payload["entity_plan"]["formula_plan"]["tool_name"] = "unknown_calculator"

        result = review_entity(**payload)

        self.assertEqual(result["decision"], "unresolved")
        self.assertIn("unsupported_calculator", {issue["code"] for issue in result["issues"]})

    def test_calculation_answer_status_must_match_solving_status(self) -> None:
        payload = calculate_payload()
        payload["draft_answer"]["status"] = "needs_data"

        result = review_entity(**payload)

        self.assertEqual(result["decision"], "unresolved")
        self.assertIn("answer_status_mismatch", {issue["code"] for issue in result["issues"]})

    def test_rejects_cross_entity_retrieval_result(self) -> None:
        payload = search_payload()
        payload["retrieval_result"]["entity_index"] = 1

        with self.assertRaisesRegex(ReviewerError, "retrieval_result.entity_index"):
            review_entity(**payload)

    def test_rejects_boolean_entity_index_in_retrieval_result(self) -> None:
        payload = search_payload()
        payload["entity_index"] = 1
        payload["entity_plan"]["entity_index"] = 1
        payload["retrieval_result"]["entity_index"] = True
        payload["draft_answer"]["entity_index"] = 1

        with self.assertRaisesRegex(ReviewerError, "retrieval_result.entity_index"):
            review_entity(**payload)

    def test_rejects_cross_entity_draft_answer(self) -> None:
        payload = search_payload()
        payload["draft_answer"]["entity_index"] = 1

        with self.assertRaisesRegex(ReviewerError, "draft_answer.entity_index"):
            review_entity(**payload)

    def test_rejects_unhashable_entity_plan_intent_as_reviewer_error(self) -> None:
        payload = search_payload()
        payload["entity_plan"]["intent"] = []

        with self.assertRaisesRegex(ReviewerError, "entity_plan.intent"):
            review_entity(**payload)

    def test_compiled_graph_has_only_review_nodes_and_emits_output_contract(self) -> None:
        graph = build_reviewer_graph()
        result = graph.invoke(search_payload())

        self.assertTrue(
            {"validate_input", "deterministic_review", "finalize_review"}
            <= set(graph.get_graph().nodes)
        )
        self.assertEqual(
            set(result),
            {"entity_index", "decision", "issues", "review_round", "approved_answer"},
        )
