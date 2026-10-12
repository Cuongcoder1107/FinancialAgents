"""Tests for the sequential LangGraph Solving subgraph."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

from langchain_core.messages import AIMessage

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR))

from langgraph_agents.solving.graph import build_solving_graph, solve_entity  # noqa: E402
from langgraph_agents.solving.validators import SolvingError  # noqa: E402


class FakeLLM:
    def __init__(self, values=None):
        self.values = values or {}
        self.calls = []

    def invoke(self, messages):
        payload = json.loads(messages[1].content)
        operand = payload["operand"]["name"]
        self.calls.append(operand)
        response = {
            "status": "found",
            "value": self.values[operand],
            "value_text": str(self.values[operand]),
            "evidence_id": f"evidence-{operand}",
            "quote": payload["evidence"][0]["citation_text"],
            "reason": "Giá trị được trích từ dòng và cột được dẫn.",
        }
        return AIMessage(content=json.dumps(response, ensure_ascii=False))


def roe_inputs(*, missing=()):
    entity = {
        "company_code": "VNM",
        "company_name": "Vinamilk",
        "report_year": 2023,
        "reporting_period": "annual",
        "report_type": "consolidated",
    }
    operands = [
        {"name": "net_income", "description": "lợi nhuận sau thuế", "search_terms": ["lợi nhuận sau thuế"]},
        {"name": "beginning_equity", "description": "vốn chủ sở hữu đầu kỳ", "search_terms": ["vốn chủ sở hữu đầu năm"]},
        {"name": "ending_equity", "description": "vốn chủ sở hữu cuối kỳ", "search_terms": ["vốn chủ sở hữu cuối năm"]},
    ]
    plan = {
        "entity_index": 0,
        "intent": "calculate",
        "metric_key": "roe",
        "formula_plan": {
            "metric": "roe",
            "display_name": "ROE",
            "tool_name": "calculate_roe",
            "formula": "net_income / ((beginning_equity + ending_equity) / 2) * 100",
            "result_unit": "%",
            "operands": operands,
        },
    }
    values = {
        "net_income": 10,
        "beginning_equity": 80,
        "ending_equity": 120,
    }
    evidence_groups = []
    for operand in operands:
        name = operand["name"]
        chunks = [] if name in missing else [
            {
                "chunk_id": f"evidence-{name}",
                "text": f"{operand['description']}: {values[name]}",
                "source": "annual-report.pdf",
                "page_start": 1,
                "page_end": 1,
                "report_year": 2023,
                "reporting_period": "annual",
                "report_type": "consolidated",
            }
        ]
        evidence_groups.append(
            {"purpose": "operand", "operand_name": name, "chunks": chunks}
        )
    retrieval = {
        "entity_index": 0,
        "status": "needs_evidence" if missing else "retrieved",
        "entity": entity,
        "evidence_groups": evidence_groups,
        "missing_operands": list(missing),
    }
    return {
        "question": "Tính ROE của Vinamilk năm 2023",
        "entity_index": 0,
        "entity": entity,
        "entity_plan": plan,
        "retrieval_result": retrieval,
    }, values


class SolvingGraphTests(unittest.TestCase):
    def test_extracts_operands_sequentially_then_calculates(self):
        payload, values = roe_inputs()
        llm = FakeLLM(values)
        result = solve_entity(**payload, llm=llm)

        self.assertEqual(
            llm.calls,
            ["net_income", "beginning_equity", "ending_equity"],
        )
        self.assertEqual(result["status"], "calculated")
        self.assertEqual(result["value"], 10.0)
        self.assertEqual(result["unit"], "%")
        self.assertEqual(result["operand_values"], values)
        self.assertEqual(len(result["citations"]), 3)
        self.assertIn("10.00%", result["answer"])

    def test_missing_operand_returns_needs_data_and_still_processes_other_operands(self):
        payload, values = roe_inputs(missing={"ending_equity"})
        llm = FakeLLM(values)
        result = solve_entity(**payload, llm=llm)

        self.assertEqual(llm.calls, ["net_income", "beginning_equity"])
        self.assertEqual(result["status"], "needs_data")
        self.assertEqual(result["missing_operands"], ["ending_equity"])
        self.assertIsNone(result["answer"])

    def test_compiled_graph_contains_sequential_extraction_and_calculation_nodes(self):
        payload, _ = roe_inputs()
        graph = build_solving_graph(llm=FakeLLM({"net_income": 10, "beginning_equity": 80, "ending_equity": 120}))
        self.assertTrue(
            {"validate_input", "extract_operand", "calculate", "finalize"}
            <= set(graph.get_graph().nodes)
        )
        self.assertEqual(graph.invoke(payload)["result"]["status"], "calculated")

    def test_rejects_formula_plan_that_does_not_match_calculator_arguments(self):
        payload, _ = roe_inputs()
        payload["entity_plan"]["formula_plan"]["tool_name"] = "calculate_current_ratio"
        with self.assertRaises(SolvingError):
            solve_entity(**payload, llm=FakeLLM())

    def test_rejects_citation_quote_not_found_in_source_evidence(self):
        payload, values = roe_inputs()

        class InvalidCitationLLM(FakeLLM):
            def invoke(self, messages):
                result = json.loads(super().invoke(messages).content)
                result["quote"] = "not in the evidence"
                return AIMessage(content=json.dumps(result))

        with self.assertRaisesRegex(SolvingError, "not present"):
            solve_entity(**payload, llm=InvalidCitationLLM(values))

    def test_rejects_value_that_does_not_match_quoted_number(self):
        payload, values = roe_inputs()

        class InvalidNumberLLM(FakeLLM):
            def invoke(self, messages):
                result = json.loads(super().invoke(messages).content)
                result["value"] = result["value"] + 5
                return AIMessage(content=json.dumps(result))

        with self.assertRaisesRegex(SolvingError, "does not match"):
            solve_entity(**payload, llm=InvalidNumberLLM(values))


if __name__ == "__main__":
    unittest.main()
