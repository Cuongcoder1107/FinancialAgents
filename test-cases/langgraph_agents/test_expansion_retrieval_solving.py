"""Tests for the Expansion -> Retrieval -> Solving orchestration graph."""

from __future__ import annotations

import sys
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR))

from langgraph_agents.integration.expansion_retrieval_solving import (  # noqa: E402
    build_expansion_retrieval_solving_graph,
)
from langgraph_agents.integration.answer_generation import generate_answer  # noqa: E402
from langgraph_agents.solving import run_log  # noqa: E402


class FakeGraph:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def invoke(self, payload):
        self.calls.append(payload)
        return {"result": self.result(payload) if callable(self.result) else self.result}


class FakeAnswerLLM:
    def __init__(self):
        self.calls = []

    def invoke(self, messages):
        payload = json.loads(messages[-1].content)
        self.calls.append(payload)
        intent = payload["intent"]
        if intent == "calculate":
            answer = "ROE của Company AAA năm 2024 là 10.00%."
        else:
            answer = "Chiến lược của Company BBB được mô tả trong tài liệu."
        return AIMessage(
            content=json.dumps(
                {"answer": answer, "cited_evidence_ids": [item["chunk_id"] for item in payload["evidence"]]},
                ensure_ascii=False,
            )
        )


class FailIfCalledAnswerLLM:
    def invoke(self, _messages):
        raise AssertionError("LLM must not generate an answer without sufficient data")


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

    def test_answer_generation_does_not_call_llm_when_retrieval_has_no_evidence(self):
        state = {
            "question": "Chiến lược AAA là gì?",
            "queue": [{"entity_index": 0, "entity": entity("AAA", calculate=False), "entity_plan": {"intent": "search"}}],
            "cursor": 1,
            "retrievals": [
                {"entity_index": 0, "status": "needs_evidence", "evidence_groups": []}
            ],
        }

        output = generate_answer(state, llm=FailIfCalledAnswerLLM())["generated_answers"][0]

        self.assertEqual(output["status"], "needs_evidence")
        self.assertIn("chưa truy xuất được bằng chứng", output["answer"])
        self.assertEqual(output["citations"], [])

    def test_answer_generation_does_not_let_llm_answer_uncalculated_metric(self):
        chunk = {
            "chunk_id": "evidence-0",
            "source": "AAA.txt",
            "page_start": 8,
            "text": "Dữ liệu tài chính liên quan.",
        }
        state = {
            "question": "Tính ROE AAA năm 2024",
            "queue": [
                {
                    "entity_index": 0,
                    "entity": entity("AAA", calculate=True),
                    "entity_plan": {"intent": "calculate"},
                }
            ],
            "cursor": 1,
            "retrievals": [
                {
                    "entity_index": 0,
                    "status": "retrieved",
                    "evidence_groups": [{"chunks": [chunk]}],
                }
            ],
            "solvings": [
                {
                    "entity_index": 0,
                    "status": "needs_data",
                    "missing_operands": ["ending_equity"],
                    "ambiguous_operands": [],
                    "citations": [{"evidence_id": "evidence-0"}],
                }
            ],
        }

        output = generate_answer(state, llm=FailIfCalledAnswerLLM())["generated_answers"][0]

        self.assertEqual(output["status"], "needs_data")
        self.assertIn("ending_equity", output["answer"])
        self.assertNotIn("ROE là", output["answer"])
        self.assertEqual(output["citations"][0]["evidence_id"], "evidence-0")

    def test_calculate_flows_through_retrieval_then_solving_and_returns_answer(self):
        calc_entity = entity("AAA", calculate=True)
        search_entity = entity("BBB", calculate=False)
        formula_plan = {
            "metric": "net_margin",
            "display_name": "Net margin",
            "tool_name": "calculate_net_margin",
            "result_unit": "%",
            "operands": [
                {"name": "net_income", "description": "lợi nhuận sau thuế"},
                {"name": "net_revenue", "description": "doanh thu thuần"},
            ],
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
                "evidence_groups": (
                    [
                        {
                            "purpose": "operand",
                            "operand_name": operand["name"],
                            "chunks": [
                                {
                                    "chunk_id": (
                                        f"evidence-{payload['entity_index']}"
                                        if operand["name"] == "net_income"
                                        else f"evidence-{payload['entity_index']}-net-revenue"
                                    ),
                                    "company_code": payload["entity"]["company_code"],
                                    "source": f"{payload['entity']['company_code']}.txt",
                                    "report_year": 2024,
                                    "reporting_period": "annual",
                                    "report_type": "consolidated",
                                    "text": "Evidence text.",
                                }
                            ],
                        }
                        for operand in payload["entity_plan"]["formula_plan"]["operands"]
                    ]
                    if payload["entity_plan"]["intent"] == "calculate"
                    else [
                        {
                            "purpose": "search",
                            "operand_name": None,
                            "chunks": [
                                {
                                    "chunk_id": f"evidence-{payload['entity_index']}",
                                    "company_code": payload["entity"]["company_code"],
                                    "source": f"{payload['entity']['company_code']}.txt",
                                    "report_year": 2024,
                                    "reporting_period": "annual",
                                    "report_type": "consolidated",
                                    "text": "Evidence text.",
                                }
                            ],
                        }
                    ]
                ),
                "missing_operands": [],
            }

        expansion_graph = FakeGraph(expansion)
        retrieval_graph = FakeGraph(retrieve)
        solving_graph = FakeGraph(
            {
                "entity_index": 0,
                "status": "calculated",
                "value": 10.0,
                "unit": "%",
                "metric": "ROS",
                "calculator_inputs": {"net_income": 10, "net_revenue": 100},
                "citations": [
                    {"operand_name": "net_income", "evidence_id": "evidence-0"},
                    {
                        "operand_name": "net_revenue",
                        "evidence_id": "evidence-0-net-revenue",
                    },
                ],
            }
        )
        answer_llm = FakeAnswerLLM()
        graph = build_expansion_retrieval_solving_graph(
            expansion_graph=expansion_graph,
            retrieval_graph=retrieval_graph,
            solving_graph=solving_graph,
            answer_llm=answer_llm,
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
        self.assertEqual(
            result["answers"],
            [
                "ROE của Company AAA năm 2024 là 10.00%.",
                "Chiến lược của Company BBB được mô tả trong tài liệu.",
            ],
        )
        self.assertEqual(result["answer"], "ROE của Company AAA năm 2024 là 10.00%.\nChiến lược của Company BBB được mô tả trong tài liệu.")
        self.assertEqual(
            [item["status"] for item in result["reviewer_results"]],
            ["passed_step_3", "passed_step_3"],
        )
        self.assertNotIn("answer", result["solvings"][0])
        self.assertEqual(result["generated_answers"][0]["citations"][0]["evidence_id"], "evidence-0")
        self.assertEqual(result["generated_answers"][1]["citations"][0]["evidence_id"], "evidence-1")
        self.assertEqual([call["intent"] for call in answer_llm.calls], ["calculate", "search"])
        self.assertEqual(result["retrievals"][1]["intent"], "search")
        self.assertEqual(log_data["status"], "completed")
        logged_steps = {
            (event["agent"], event["step"], event["phase"]) for event in log_data["events"]
        }
        self.assertIn(("expansion_retrieval_solving", "solve_entity", "input"), logged_steps)
        self.assertIn(("expansion_retrieval_solving", "solve_entity", "output"), logged_steps)
        self.assertIn(("answer_generation", "generate_answer", "input"), logged_steps)
        self.assertIn(("answer_generation", "generate_answer", "output"), logged_steps)

    def test_other_intent_returns_direct_response_without_retrieval_or_solving(self):
        expansion_graph = FakeGraph(
            {"intent": "other", "direct_response": "Xin chào", "entities": [], "entity_plans": []}
        )

        def fail(_):
            raise AssertionError("downstream agents must not run")

        retrieval_graph = FakeGraph(fail)
        solving_graph = FakeGraph(fail)
        answer_llm = FakeAnswerLLM()
        result = build_expansion_retrieval_solving_graph(
            expansion_graph=expansion_graph,
            retrieval_graph=retrieval_graph,
            solving_graph=solving_graph,
            answer_llm=answer_llm,
        ).invoke({"question": "Xin chào"})["result"]

        self.assertEqual(result["answer"], "Xin chào")
        self.assertEqual(result["retrievals"], [])
        self.assertEqual(result["solvings"], [])
        self.assertEqual(retrieval_graph.calls, [])
        self.assertEqual(solving_graph.calls, [])
        self.assertEqual(answer_llm.calls, [])


if __name__ == "__main__":
    unittest.main()
