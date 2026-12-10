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
    _merge_retrieval_evidence,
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

    def test_empty_search_retry_exposes_latest_status_and_keeps_accumulated_evidence(self):
        previous = {
            "intent": "search",
            "status": "retrieved",
            "evidence_groups": [
                {
                    "purpose": "query",
                    "operand_name": None,
                    "chunks": [{"chunk_id": "evidence-old", "text": "Prior evidence."}],
                }
            ],
            "missing_operands": [],
        }
        current = {
            "intent": "search",
            "status": "needs_evidence",
            "evidence_groups": [],
            "missing_operands": [],
        }

        merged = _merge_retrieval_evidence(previous, current)

        self.assertEqual(merged["status"], "retrieved")
        self.assertEqual(merged["latest_retrieval_status"], "needs_evidence")
        self.assertEqual(
            merged["evidence_groups"][0]["chunks"][0]["chunk_id"],
            "evidence-old",
        )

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

    def test_single_calculate_entity_flows_through_review_and_returns_approved_answer(self):
        calc_entity = entity("AAA", calculate=True)
        formula_plan = {
            "metric": "roe",
            "display_name": "ROE",
            "tool_name": "calculate_roe",
            "formula": "net_income / ((beginning_equity + ending_equity) / 2) * 100",
            "result_unit": "%",
            "operands": [
                {"name": "net_income", "description": "lợi nhuận sau thuế", "search_terms": ["lợi nhuận sau thuế"]},
                {"name": "beginning_equity", "description": "vốn chủ sở hữu đầu kỳ", "search_terms": ["vốn chủ sở hữu đầu kỳ"]},
                {"name": "ending_equity", "description": "vốn chủ sở hữu cuối kỳ", "search_terms": ["vốn chủ sở hữu cuối kỳ"]},
            ],
        }
        expansion = {
            "intent": "calculate",
            "direct_response": None,
            "entities": [calc_entity],
            "entity_plans": [
                {
                    "entity_index": 0,
                    "intent": "calculate",
                    "formula_plan": formula_plan,
                    "retrieval_plan": {},
                },
            ],
        }

        def retrieve(payload):
            operands = payload["entity_plan"]["formula_plan"]["operands"]
            evidence_groups = [
                {
                    "purpose": "operand",
                    "operand_name": operand["name"],
                    "chunks": [
                        {
                            "chunk_id": f"evidence-{payload['entity_index']}-{operand['name']}",
                            "source": f"{payload['entity']['company_code']}.txt",
                            "company_code": payload["entity"]["company_code"],
                            "company_name": payload["entity"]["company_name"],
                            "report_year": 2024,
                            "reporting_period": "annual",
                            "report_type": "consolidated",
                            "table_unit": "VND",
                            "text": "Evidence text.",
                        }
                    ],
                }
                for operand in operands
            ]
            return {
                "entity_index": payload["entity_index"],
                "intent": payload["entity_plan"]["intent"],
                "status": "retrieved",
                "entity": payload["entity"],
                "evidence_groups": evidence_groups,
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
                "metric": "ROE",
                "operand_values": {
                    "net_income": "10",
                    "beginning_equity": "80",
                    "ending_equity": "120",
                },
                "operand_units": {
                    "net_income": "VND",
                    "beginning_equity": "VND",
                    "ending_equity": "VND",
                },
                "calculator_inputs": {
                    "net_income": 10,
                    "beginning_equity": 80,
                    "ending_equity": 120,
                },
                "missing_operands": [],
                "ambiguous_operands": [],
                "citations": [
                    {"operand_name": "net_income", "evidence_id": "evidence-0-net_income"},
                    {"operand_name": "beginning_equity", "evidence_id": "evidence-0-beginning_equity"},
                    {"operand_name": "ending_equity", "evidence_id": "evidence-0-ending_equity"},
                ],
            }
        )
        answer_llm = FakeAnswerLLM()
        graph = build_expansion_retrieval_solving_graph(
            expansion_graph=expansion_graph,
            retrieval_graph=retrieval_graph,
            solving_graph=solving_graph,
            answer_llm=answer_llm,
            aggregate_llm=FailIfCalledAnswerLLM(),
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            log_path = Path(temp_dir) / "log.json"
            with patch.object(run_log, "LOG_FILE", log_path):
                result = graph.invoke({"question": "Tính ROE AAA, tra cứu chiến lược BBB."})["result"]
            log_data = json.loads(log_path.read_text(encoding="utf-8"))

        self.assertEqual([call["entity_index"] for call in retrieval_graph.calls], [0])
        self.assertEqual(len(solving_graph.calls), 1)
        self.assertEqual(solving_graph.calls[0]["entity_plan"]["formula_plan"], formula_plan)
        self.assertEqual(solving_graph.calls[0]["retrieval_result"]["entity_index"], 0)
        self.assertEqual(result["answers"], [result["answer"]])
        self.assertTrue(result["answer"].startswith("ROE của AAA năm 2024 là **10.00%**."))
        self.assertIn("vốn chủ sở hữu đầu kỳ: **80 VND**", result["answer"])
        self.assertIn("10 ÷ ((80 + 120) ÷ 2) × 100 = **10.00%**", result["answer"])
        self.assertEqual(result["final_answer_review_status"], "approved")
        self.assertEqual(
            {citation["evidence_id"] for citation in result["citations"]},
            {
                "evidence-0-net_income",
                "evidence-0-beginning_equity",
                "evidence-0-ending_equity",
            },
        )
        self.assertNotIn("answer", result["solvings"][0])
        self.assertEqual(
            len(result["review_results"][0]["approved_answer"]["citations"]),
            3,
        )
        self.assertEqual(answer_llm.calls, [])
        self.assertEqual(result["review_status"], "approved", result["review_history"])
        self.assertEqual(result["review_results"][0]["decision"], "approved")
        self.assertEqual(log_data["status"], "completed")
        logged_steps = {
            (event["agent"], event["step"], event["phase"]) for event in log_data["events"]
        }
        self.assertIn(("expansion_retrieval_solving", "solve_entity", "input"), logged_steps)
        self.assertIn(("expansion_retrieval_solving", "solve_entity", "output"), logged_steps)
        self.assertIn(("answer_generation", "generate_answer", "input"), logged_steps)
        self.assertIn(("answer_generation", "generate_answer", "output"), logged_steps)

    def test_multiple_search_entities_aggregate_approved_answers_and_preserve_citations(self):
        entities = [
            entity("AAA", calculate=False),
            entity("BBB", calculate=False),
        ]
        plans = [
            {
                "entity_index": index,
                "intent": "search",
                "metric_key": None,
                "formula_plan": None,
                "retrieval_plan": {
                    "semantic_query": f"strategy {item['company_code']}",
                    "keywords": ["strategy"],
                    "required_chunk_type": "text",
                },
            }
            for index, item in enumerate(entities)
        ]
        def expand(payload):
            if "review_feedback" in payload:
                self.assertEqual(payload["review_entity_index"], 1)
                self.assertEqual(payload["review_entity"]["company_code"], "BBB")
                revised_plan = dict(plans[1])
                revised_plan["retrieval_plan"] = {
                    **plans[1]["retrieval_plan"],
                    "keywords": ["strategy", "business"],
                }
                return {
                    "entity_index": 1,
                    "entity": entities[1],
                    "entity_plan": revised_plan,
                }
            return {
                "intent": "search",
                "direct_response": None,
                "entities": entities,
                "entity_plans": plans,
            }

        expansion_graph = FakeGraph(expand)

        retrieval_counts = {"AAA": 0, "BBB": 0}
        def retrieve(payload):
            item = payload["entity"]
            code = item["company_code"]
            retrieval_counts[code] += 1
            evidence_id = (
                "evidence-BBB-initial"
                if code == "BBB" and retrieval_counts[code] == 1
                else f"evidence-{code}"
            )
            chunk = {
                "chunk_id": evidence_id,
                "text": f"Evidence for {code}.",
                "source": f"{code}.pdf",
                "company_code": code,
                "company_name": item["company_name"],
                "reporting_period": "annual",
                "report_type": "consolidated",
            }
            if code == "AAA" or retrieval_counts[code] > 1:
                chunk["report_year"] = 2024
            return {
                "entity_index": payload["entity_index"],
                "intent": "search",
                "status": "retrieved",
                "entity": item,
                "evidence_groups": [
                    {
                        "purpose": "query",
                        "operand_name": None,
                        "chunks": [chunk],
                    }
                ],
                "missing_operands": [],
            }

        class PerEntityAnswerLLM:
            def __init__(self):
                self.calls = []

            def invoke(self, messages):
                payload = json.loads(messages[-1].content)
                self.calls.append(payload)
                code = payload["entity"]["company_code"]
                evidence_id = payload["evidence"][-1]["chunk_id"]
                return AIMessage(
                    content=json.dumps(
                        {
                            "answer": f"Chiến lược của {code} là ...",
                            "cited_evidence_ids": [evidence_id],
                        },
                        ensure_ascii=False,
                    )
                )

        class AggregateLLM:
            def __init__(self):
                self.calls = []

            def invoke(self, messages):
                payload = json.loads(messages[-1].content)
                self.calls.append(payload)
                return AIMessage(
                    content=json.dumps(
                        {"answer": "Tổng hợp chiến lược của AAA và BBB."},
                        ensure_ascii=False,
                    )
                )

        answer_llm = PerEntityAnswerLLM()
        aggregate_llm = AggregateLLM()
        graph = build_expansion_retrieval_solving_graph(
            expansion_graph=expansion_graph,
            retrieval_graph=FakeGraph(retrieve),
            solving_graph=FakeGraph({}),
            answer_llm=answer_llm,
            aggregate_llm=aggregate_llm,
        )

        result = graph.invoke(
            {"question": "So sánh chiến lược kinh doanh của AAA và BBB."}
        )["result"]

        self.assertEqual(len(expansion_graph.calls), 2)
        self.assertEqual(retrieval_counts, {"AAA": 1, "BBB": 2})
        self.assertEqual(len(answer_llm.calls), 3)
        self.assertEqual(len(aggregate_llm.calls), 1)
        aggregation_payload = aggregate_llm.calls[0]
        self.assertEqual(
            [item["entity"]["company_code"] for item in aggregation_payload["approved_entity_answers"]],
            ["AAA", "BBB"],
        )
        self.assertEqual(aggregation_payload["unresolved_entities"], [])
        self.assertEqual(result["answer"], "Tổng hợp chiến lược của AAA và BBB.")
        self.assertEqual(result["review_status"], "approved")
        self.assertEqual(result["final_answer_review_status"], "not_reviewed")
        self.assertEqual(
            {citation["evidence_id"] for citation in result["citations"]},
            {"evidence-AAA", "evidence-BBB"},
        )
        self.assertEqual(len(result["review_results"]), 2)
        self.assertEqual(
            [review["decision"] for review in result["review_history"]],
            ["approved", "retry", "approved"],
        )

    def test_single_search_entity_retries_with_feedback_and_merges_evidence(self):
        search_entity = entity("BBB", calculate=False)
        initial_plan = {
            "entity_index": 0,
            "intent": "search",
            "metric_key": None,
            "formula_plan": None,
            "retrieval_plan": {
                "semantic_query": "chiến lược kinh doanh",
                "keywords": ["chiến lược"],
                "required_chunk_type": "text",
            },
        }
        revised_plan = {
            **initial_plan,
            "retrieval_plan": {
                "semantic_query": "chiến lược kinh doanh và doanh thu",
                "keywords": ["chiến lược", "doanh thu"],
                "required_chunk_type": "text",
            },
        }

        def expand(payload):
            if "review_feedback" in payload:
                self.assertEqual(payload["review_entity"], search_entity)
                self.assertTrue(payload["review_feedback"])
                return {
                    "entity_index": 0,
                    "entity": search_entity,
                    "entity_plan": revised_plan,
                }
            return {
                "intent": "search",
                "direct_response": None,
                "entities": [search_entity],
                "entity_plans": [initial_plan],
            }

        first_chunk = {
            "chunk_id": "evidence-initial",
            "text": "Thông tin cơ bản về chiến lược.",
            "source": "BBB-2024.pdf",
            "company_code": "BBB",
            "company_name": "Company BBB",
            "reporting_period": "annual",
            "report_type": "consolidated",
        }
        new_chunk = {
            **first_chunk,
            "chunk_id": "evidence-retry",
            "report_year": 2024,
            "text": "Thông tin bổ sung về doanh thu.",
        }

        def retrieve(payload):
            round_chunks = [first_chunk] if len(retrieval_graph.calls) == 1 else [new_chunk]
            return {
                "entity_index": 0,
                "intent": "search",
                "status": "retrieved",
                "entity": search_entity,
                "evidence_groups": [
                    {"purpose": "query", "operand_name": None, "chunks": round_chunks}
                ],
                "missing_operands": [],
            }

        expansion_graph = FakeGraph(expand)
        retrieval_graph = FakeGraph(retrieve)

        class RetryAnswerLLM:
            def __init__(self):
                self.calls = 0

            def invoke(self, messages):
                self.calls += 1
                payload = json.loads(messages[-1].content)
                cited_ids = (
                    ["evidence-initial"]
                    if self.calls == 1
                    else ["evidence-retry"]
                )
                return AIMessage(
                    content=json.dumps(
                        {
                            "answer": "Chiến lược của Company BBB được mô tả trong tài liệu.",
                            "cited_evidence_ids": cited_ids,
                        },
                        ensure_ascii=False,
                    )
                )

        answer_llm = RetryAnswerLLM()
        graph = build_expansion_retrieval_solving_graph(
            expansion_graph=expansion_graph,
            retrieval_graph=retrieval_graph,
            solving_graph=FakeGraph({}),
            answer_llm=answer_llm,
            max_review_rounds=2,
        )

        result = graph.invoke({"question": "Chiến lược kinh doanh của BBB năm 2024?"})["result"]

        self.assertEqual(len(expansion_graph.calls), 2)
        self.assertEqual(len(retrieval_graph.calls), 2)
        self.assertEqual(
            retrieval_graph.calls[1]["entity_plan"]["retrieval_plan"]["keywords"],
            ["chiến lược", "doanh thu"],
        )
        self.assertEqual(result["review_status"], "approved", result["review_history"])
        self.assertEqual(result["review_results"][0]["decision"], "approved")
        self.assertEqual(len(result["review_history"]), 2)
        self.assertEqual(len(result["retrieval_history"]), 2)
        merged_ids = {
            chunk["chunk_id"]
            for group in result["retrievals"][0]["evidence_groups"]
            for chunk in group["chunks"]
        }
        self.assertEqual(merged_ids, {"evidence-initial", "evidence-retry"})

    def test_failed_retry_keeps_failed_status_while_retaining_prior_evidence(self):
        search_entity = entity("BBB", calculate=False)
        plan = {
            "entity_index": 0,
            "intent": "search",
            "metric_key": None,
            "formula_plan": None,
            "retrieval_plan": {
                "semantic_query": "chiến lược",
                "keywords": ["chiến lược"],
                "required_chunk_type": "text",
            },
        }
        chunk = {
            "chunk_id": "evidence-initial",
            "text": "Thông tin về chiến lược.",
            "source": "BBB-2024.pdf",
            "company_code": "BBB",
            "company_name": "Company BBB",
            "reporting_period": "annual",
            "report_type": "consolidated",
        }

        def expand(payload):
            if "review_feedback" in payload:
                return {
                    "entity_index": 0,
                    "entity": search_entity,
                    "entity_plan": plan,
                }
            return {
                "intent": "search",
                "direct_response": None,
                "entities": [search_entity],
                "entity_plans": [plan],
            }

        def retrieve(_payload):
            if len(retrieval_graph.calls) == 1:
                return {
                    "entity_index": 0,
                    "intent": "search",
                    "status": "retrieved",
                    "entity": search_entity,
                    "evidence_groups": [
                        {"purpose": "query", "operand_name": None, "chunks": [chunk]}
                    ],
                    "missing_operands": [],
                }
            return {
                "entity_index": 0,
                "intent": "search",
                "status": "failed",
                "entity": search_entity,
                "evidence_groups": [],
                "missing_operands": [],
            }

        expansion_graph = FakeGraph(expand)
        retrieval_graph = FakeGraph(retrieve)
        graph = build_expansion_retrieval_solving_graph(
            expansion_graph=expansion_graph,
            retrieval_graph=retrieval_graph,
            solving_graph=FakeGraph({}),
            answer_llm=FakeAnswerLLM(),
            max_review_rounds=2,
        )

        result = graph.invoke({"question": "Chiến lược kinh doanh BBB năm 2024?"})["result"]

        self.assertEqual(len(retrieval_graph.calls), 2)
        self.assertEqual(result["retrieval_history"][-1]["status"], "failed")
        self.assertEqual(result["retrievals"][0]["status"], "failed")
        self.assertEqual(
            result["retrievals"][0]["latest_retrieval_status"],
            "failed",
        )
        self.assertEqual(
            result["retrievals"][0]["evidence_groups"][0]["chunks"][0]["chunk_id"],
            "evidence-initial",
        )
        self.assertEqual(result["review_status"], "unresolved")

    def test_retry_limit_returns_unresolved_without_approving_draft(self):
        search_entity = entity("BBB", calculate=False)
        plan = {
            "entity_index": 0,
            "intent": "search",
            "metric_key": None,
            "formula_plan": None,
            "retrieval_plan": {
                "semantic_query": "chiến lược",
                "keywords": ["chiến lược"],
                "required_chunk_type": "text",
            },
        }
        expansion_graph = FakeGraph(
            {
                "intent": "search",
                "direct_response": None,
                "entities": [search_entity],
                "entity_plans": [plan],
            }
        )
        retrieval_graph = FakeGraph(
            {
                "entity_index": 0,
                "intent": "search",
                "status": "needs_evidence",
                "entity": search_entity,
                "evidence_groups": [],
                "missing_operands": [],
            }
        )
        graph = build_expansion_retrieval_solving_graph(
            expansion_graph=expansion_graph,
            retrieval_graph=retrieval_graph,
            solving_graph=FakeGraph({}),
            answer_llm=FailIfCalledAnswerLLM(),
            max_review_rounds=1,
        )

        result = graph.invoke({"question": "Chiến lược kinh doanh BBB năm 2024?"})["result"]

        self.assertEqual(result["review_status"], "unresolved")
        self.assertIsNone(result["answer"])
        self.assertEqual(result["review_results"][0]["decision"], "unresolved")
        self.assertEqual(len(retrieval_graph.calls), 1)
        self.assertEqual(len(result["draft_answers"]), 1)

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
