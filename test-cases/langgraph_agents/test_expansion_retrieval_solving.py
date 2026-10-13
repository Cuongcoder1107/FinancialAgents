"""Tests for the Expansion -> Retrieval -> Solving orchestration graph."""

from __future__ import annotations

import sys
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR))

from langgraph_agents.integration.expansion_retrieval_solving import (  # noqa: E402
    build_expansion_retrieval_solving_graph,
)
from langgraph_agents.solving import run_log  # noqa: E402


class FakeGraph:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def invoke(self, payload):
        self.calls.append(payload)
        return {"result": self.result(payload) if callable(self.result) else self.result}


def entity(code, *, calculate):
    return {
        "company_code": code,
        "company_name": f"Company {code}",
        "report_year": 2024,
        "reporting_period": "annual",
        "report_type": "consolidated",
        "key": {"semantic_query": "ROE" if calculate else "strategy", "keywords": ["ROE"]},
        "need_calculate": calculate,
    }


class ExpansionRetrievalSolvingTests(unittest.TestCase):
    def setUp(self):
        self._log_temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._log_temp_dir.cleanup)
        self._log_path_patch = patch.object(
            run_log, "LOG_FILE", Path(self._log_temp_dir.name) / "log.json"
        )
        self._log_path_patch.start()
        self.addCleanup(self._log_path_patch.stop)

    def test_calculate_flows_through_retrieval_then_solving_and_returns_answer(self):
        calc_entity = entity("AAA", calculate=True)
        search_entity = entity("BBB", calculate=False)
        formula_plan = {
            "metric": "roe",
            "display_name": "ROE",
            "tool_name": "calculate_roe",
            "result_unit": "%",
            "operands": [{"name": "net_income", "description": "lợi nhuận sau thuế", "search_terms": ["lợi nhuận sau thuế"]}],
        }
        expansion = {
            "intent": "calculate",
            "direct_response": None,
            "entities": [calc_entity, search_entity],
            "entity_plans": [
                {
                    "entity_index": 0,
                    "intent": "calculate",
                    "formula_plan": formula_plan,
                    "retrieval_plan": {},
                },
                {
                    "entity_index": 1,
                    "intent": "search",
                    "formula_plan": None,
                    "retrieval_plan": {},
                },
            ],
        }

        def retrieve(payload):
            return {
                "entity_index": payload["entity_index"],
                "intent": payload["entity_plan"]["intent"],
                "status": "retrieved",
                "entity": payload["entity"],
                "evidence_groups": [{"purpose": "operand", "operand_name": "net_income", "chunks": []}],
                "missing_operands": [],
            }

        expansion_graph = FakeGraph(expansion)
        retrieval_graph = FakeGraph(retrieve)
        solving_graph = FakeGraph(
            {
                "entity_index": 0,
                "status": "calculated",
                "answer": "ROE của Company AAA năm 2024 là 10.00%.",
                "value": 10.0,
                "unit": "%",
            }
        )
        graph = build_expansion_retrieval_solving_graph(
            expansion_graph=expansion_graph,
            retrieval_graph=retrieval_graph,
            solving_graph=solving_graph,
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            log_path = Path(temp_dir) / "log.json"
            with patch.object(run_log, "LOG_FILE", log_path):
                result = graph.invoke({"question": "Tính ROE AAA, tra cứu chiến lược BBB."})["result"]
            log_data = json.loads(log_path.read_text(encoding="utf-8"))

        self.assertEqual([call["entity_index"] for call in retrieval_graph.calls], [0, 1])
        self.assertEqual(len(solving_graph.calls), 1)
        self.assertEqual(solving_graph.calls[0]["entity_plan"]["formula_plan"], formula_plan)
        self.assertEqual(solving_graph.calls[0]["retrieval_result"]["entity_index"], 0)
        self.assertEqual(result["answers"], ["ROE của Company AAA năm 2024 là 10.00%."])
        self.assertEqual(result["answer"], "ROE của Company AAA năm 2024 là 10.00%.")
        self.assertEqual(result["retrievals"][1]["intent"], "search")
        self.assertEqual(log_data["status"], "completed")
        logged_steps = {
            (event["agent"], event["step"], event["phase"]) for event in log_data["events"]
        }
        self.assertIn(("expansion_retrieval_solving", "solve_entity", "input"), logged_steps)
        self.assertIn(("expansion_retrieval_solving", "solve_entity", "output"), logged_steps)

    def test_other_intent_returns_direct_response_without_retrieval_or_solving(self):
        expansion_graph = FakeGraph(
            {"intent": "other", "direct_response": "Xin chào", "entities": [], "entity_plans": []}
        )

        def fail(_):
            raise AssertionError("downstream agents must not run")

        retrieval_graph = FakeGraph(fail)
        solving_graph = FakeGraph(fail)
        result = build_expansion_retrieval_solving_graph(
            expansion_graph=expansion_graph,
            retrieval_graph=retrieval_graph,
            solving_graph=solving_graph,
        ).invoke({"question": "Xin chào"})["result"]

        self.assertEqual(result["answer"], "Xin chào")
        self.assertEqual(result["retrievals"], [])
        self.assertEqual(result["solvings"], [])
        self.assertEqual(retrieval_graph.calls, [])
        self.assertEqual(solving_graph.calls, [])


if __name__ == "__main__":
    unittest.main()
