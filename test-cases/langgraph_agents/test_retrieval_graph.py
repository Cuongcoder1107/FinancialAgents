"""Tests for the Retrieval subgraph and the Expansion -> Retrieval integration graph (no network)."""

from __future__ import annotations

import sys
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR))

from langgraph_agents.integration.expansion_retrieval import (  # noqa: E402
    build_expansion_retrieval_graph,
    build_work_queue,
)
from langgraph_agents.retrieval.errors import RetrievalError  # noqa: E402
from langgraph_agents.retrieval.graph import build_retrieval_graph, retrieve_entity  # noqa: E402
from langgraph_agents.solving import run_log  # noqa: E402

QUERY_VECTOR = [1.0, 0.0]


def chunk(chunk_id, text, vector, chunk_type="table"):
    return {
        "document_id": "AAA_2024",
        "company_code": "AAA",
        "report_year": 2024,
        "chunk_id": chunk_id,
        "chunk_type": chunk_type,
        "text": text,
        "table_description": text if chunk_type == "table" else None,
        "table_unit": "VND" if chunk_type == "table" else None,
        "embedding": vector,
    }


TABLE_ROWS = [
    chunk("t1", "Lợi nhuận sau thuế 100", [1.0, 0.0]),
    chunk("t2", "Vốn chủ sở hữu 500", [0.0, 1.0]),
    chunk("t3", "Doanh thu 900", [0.7, 0.7]),
]
TEXT_ROWS = [chunk("x1", "Chiến lược kinh doanh của công ty", [1.0, 0.0], "text")]


def fake_embed(calls=None):
    def run(payload):
        if calls is not None:
            calls.append(payload["texts"])
        return [QUERY_VECTOR for _ in payload["texts"]]

    return RunnableLambda(run)


def fake_fetch(rows_by_type, calls=None):
    def run(payload):
        if calls is not None:
            calls.append(payload)
        return rows_by_type.get(payload.get("required_chunk_type"), [])

    return RunnableLambda(run)


ENTITY = {
    "company_code": "AAA",
    "company_name": "Công ty AAA",
    "report_year": 2024,
    "reporting_period": "cả năm",
    "report_type": "hợp nhất",
    "key": {"semantic_query": "ROE", "keywords": ["lợi nhuận"]},
    "need_calculate": True,
}
CALC_PLAN = {
    "entity_index": 0,
    "intent": "calculate",
    "metric_key": "roe",
    "formula_plan": {
        "operands": [
            {"name": "net_income", "description": "lợi nhuận sau thuế", "search_terms": ["lợi nhuận sau thuế"]},
            {"name": "equity", "description": "vốn chủ sở hữu", "search_terms": ["vốn chủ sở hữu"]},
        ]
    },
    "retrieval_plan": {"semantic_query": "ROE", "keywords": ["lợi nhuận"], "required_chunk_type": "table"},
}
SEARCH_ENTITY = {**ENTITY, "need_calculate": False, "key": {"semantic_query": "chiến lược", "keywords": ["chiến lược"]}}
SEARCH_PLAN = {
    "entity_index": 0,
    "intent": "search",
    "metric_key": None,
    "formula_plan": None,
    "retrieval_plan": {"semantic_query": "chiến lược", "keywords": ["chiến lược"], "required_chunk_type": "text"},
}


def request(entity=ENTITY, plan=CALC_PLAN, index=0):
    return {"question": "Câu hỏi", "entity_index": index, "entity": entity, "entity_plan": plan}


class RetrievalGraphTests(unittest.TestCase):
    def setUp(self):
        self._log_temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._log_temp_dir.cleanup)
        self._log_path_patch = patch.object(
            run_log, "LOG_FILE", Path(self._log_temp_dir.name) / "log.json"
        )
        self._log_path_patch.start()
        self.addCleanup(self._log_path_patch.stop)

    def test_direct_graph_invoke_logs_task_inputs_outputs(self):
        graph = build_retrieval_graph(
            embed=fake_embed(),
            fetch_chunks=fake_fetch({"table": TABLE_ROWS}),
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            log_path = Path(temp_dir) / "log.json"
            with patch.object(run_log, "LOG_FILE", log_path):
                result = graph.invoke(request())
            log_data = json.loads(log_path.read_text(encoding="utf-8"))
            log_text = log_path.read_text(encoding="utf-8")

        self.assertEqual(result["result"]["status"], "retrieved")
        events = log_data["events"]
        self.assertIn("retrieval", {event["agent"] for event in events})
        logged_steps = {(event["step"], event["phase"]) for event in events}
        self.assertIn(("build_tasks", "input"), logged_steps)
        self.assertIn(("build_tasks", "output"), logged_steps)
        self.assertIn(("retrieve_task", "input"), logged_steps)
        self.assertIn(("retrieve_task", "output"), logged_steps)
        self.assertIn(("collect", "output"), logged_steps)
        self.assertNotIn('"embedding"', log_text)
        self.assertNotIn('"embeddings"', log_text)
        self.assertTrue(all(event["phase"] in {"input", "output"} for event in events))

    def test_calculate_builds_one_group_per_operand(self):
        fetch_calls = []
        result = retrieve_entity(
            request(),
            embed=fake_embed(),
            fetch_chunks=fake_fetch({"table": TABLE_ROWS}, fetch_calls),
        )
        self.assertEqual(result["status"], "retrieved")
        self.assertEqual([g["operand_name"] for g in result["evidence_groups"]], ["net_income", "equity"])
        self.assertEqual(result["evidence_groups"][0]["chunks"][0]["chunk_id"], "t1")
        self.assertEqual(result["missing_operands"], [])
        self.assertEqual(len(fetch_calls), 2)
        self.assertEqual(fetch_calls[0]["company_code"], "AAA")
        self.assertEqual(fetch_calls[0]["required_chunk_type"], "table")

    def test_search_uses_single_query_group(self):
        result = retrieve_entity(
            request(SEARCH_ENTITY, SEARCH_PLAN),
            embed=fake_embed(),
            fetch_chunks=fake_fetch({"text": TEXT_ROWS}),
        )
        self.assertEqual(result["status"], "retrieved")
        self.assertEqual(len(result["evidence_groups"]), 1)
        self.assertEqual(result["evidence_groups"][0]["purpose"], "query")
        self.assertEqual(result["evidence_groups"][0]["chunks"][0]["chunk_id"], "x1")

    def test_top_k_limits_chunks(self):
        result = retrieve_entity(
            request(),
            embed=fake_embed(),
            fetch_chunks=fake_fetch({"table": TABLE_ROWS}),
            top_k=1,
        )
        self.assertTrue(all(len(g["chunks"]) == 1 for g in result["evidence_groups"]))

    def test_search_matches_structured_table_row_synonym_and_returns_column_context(self):
        irrelevant = chunk("irrelevant", "EPS diluted", [1.0, 0.0])
        target = chunk("assets", "balance sheet", [0.0, 1.0])
        target["table_header_json"] = '["Mã số", "Chỉ tiêu", "31/12/2023", "01/01/2023"]'
        target["table_rows_json"] = (
            '[{"label":"TỔNG CỘNG TÀI SẢN (270=100+200)","code":"270",'
            '"cells":["505.434.223.253","547.452.252.182"]}]'
        )
        plan = {
            **SEARCH_PLAN,
            "retrieval_plan": {
                "semantic_query": "tổng tài sản năm 2023",
                "keywords": ["tổng tài sản"],
                "required_chunk_type": "table",
            },
        }
        entity = {**SEARCH_ENTITY, "report_year": 2023, "report_type": None}
        result = retrieve_entity(
            request(entity, plan),
            embed=fake_embed(),
            fetch_chunks=fake_fetch({"table": [irrelevant, target]}),
            top_k=1,
        )

        chunk_result = result["evidence_groups"][0]["chunks"][0]
        self.assertEqual(chunk_result["chunk_id"], "assets")
        self.assertEqual(chunk_result["matched_table_rows"][0]["code"], "270")
        self.assertGreater(chunk_result["bm25_score"], 0)
        self.assertGreater(chunk_result["matched_table_rows"][0]["bm25_score"], 0)
        self.assertEqual(
            chunk_result["matched_table_rows"][0]["column_values"],
            [
                {"column": "31/12/2023", "value": "505.434.223.253"},
                {"column": "01/01/2023", "value": "547.452.252.182"},
            ],
        )

    def test_broaden_retries_without_chunk_type_then_succeeds(self):
        fetch_calls = []
        result = retrieve_entity(
            request(),
            embed=fake_embed(),
            fetch_chunks=fake_fetch({None: TABLE_ROWS}, fetch_calls),
        )
        self.assertEqual(result["status"], "retrieved")
        self.assertEqual(result["debug"]["attempts"], 2)
        self.assertEqual([c["required_chunk_type"] for c in fetch_calls], ["table", "table", None, None])

    def test_missing_evidence_reports_needs_evidence(self):
        result = retrieve_entity(request(), embed=fake_embed(), fetch_chunks=fake_fetch({}))
        self.assertEqual(result["status"], "needs_evidence")
        self.assertEqual(result["missing_operands"], ["net_income", "equity"])
        self.assertEqual(result["debug"]["total_chunks"], 0)

    def test_invalid_input_raises(self):
        with self.assertRaises(RetrievalError):
            retrieve_entity(
                {"question": "q", "entity_index": 0, "entity": {}, "entity_plan": CALC_PLAN},
                embed=fake_embed(),
                fetch_chunks=fake_fetch({}),
            )
        with self.assertRaises(RetrievalError):
            retrieve_entity(
                request(plan={**CALC_PLAN, "intent": "other"}),
                embed=fake_embed(),
                fetch_chunks=fake_fetch({}),
            )

    def test_invalid_settings_raise(self):
        with self.assertRaises(RetrievalError):
            build_retrieval_graph(top_k=0)
        with self.assertRaises(RetrievalError):
            build_retrieval_graph(vector_weight=0, keyword_weight=0)

    def test_tool_failure_becomes_retrieval_error(self):
        def boom(_):
            raise ValueError("neo4j down")

        with self.assertRaises(RetrievalError):
            retrieve_entity(request(), embed=fake_embed(), fetch_chunks=RunnableLambda(boom))


class FakeExpansionGraph:
    def __init__(self, result):
        self.result = result
        self.inputs = []

    def invoke(self, payload):
        self.inputs.append(payload)
        return {"result": self.result}


class FakeAnswerLLM:
    def __init__(self):
        self.calls = []

    def invoke(self, messages):
        payload = json.loads(messages[-1].content)
        self.calls.append(payload)
        evidence = payload["evidence"]
        return AIMessage(
            content=json.dumps(
                {
                    "answer": "Đây là câu trả lời được tổng hợp từ báo cáo.",
                    "cited_evidence_ids": [item["chunk_id"] for item in evidence[:1]],
                },
                ensure_ascii=False,
            )
        )


class FakeReviewerGraph:
    def invoke(self, payload):
        return {
            "result": {
                "entity_index": payload["entity_index"],
                "decision": "approved",
                "findings": [],
                "review_round": payload["review_round"],
                "answer": payload["generated_answer"]["answer"],
                "citations": payload["generated_answer"]["citations"],
            }
        }


class RetryReviewerGraph:
    def __init__(self, *, always_needs_retrieval=False):
        self.always_needs_retrieval = always_needs_retrieval
        self.calls = []

    def invoke(self, payload):
        self.calls.append(payload)
        if self.always_needs_retrieval or len(self.calls) == 1:
            return {
                "result": {
                    "entity_index": payload["entity_index"],
                    "decision": "needs_retrieval",
                    "findings": [
                        {
                            "category": "missing_detail",
                            "reason": "Cần truy vấn lại theo thuật ngữ cụ thể.",
                            "required_search_terms": ["chiến lược tăng trưởng"],
                        }
                    ],
                    "review_round": payload["review_round"],
                    "answer": None,
                    "citations": [],
                }
            }
        return FakeReviewerGraph().invoke(payload)


def expansion_result():
    other_plan = {"entity_index": 1, "intent": "other", "retrieval_plan": {}, "formula_plan": None}
    plan1 = {**SEARCH_PLAN, "entity_index": 2}
    return {
        "intent": "calculate",
        "direct_response": None,
        "entities": [ENTITY, SEARCH_ENTITY],
        "entity_plans": [plan1, CALC_PLAN, other_plan],
    }


class ExpansionRetrievalGraphTests(unittest.TestCase):
    def setUp(self):
        self._log_temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._log_temp_dir.cleanup)
        self._log_path_patch = patch.object(
            run_log, "LOG_FILE", Path(self._log_temp_dir.name) / "log.json"
        )
        self._log_path_patch.start()
        self.addCleanup(self._log_path_patch.stop)

    def _graph(self, expansion, rows=None, fetch=None, reviewer=None):
        retrieval = build_retrieval_graph(
            embed=fake_embed(),
            fetch_chunks=fetch or fake_fetch(rows or {"table": TABLE_ROWS, "text": TEXT_ROWS}),
        )
        return build_expansion_retrieval_graph(
            expansion_graph=FakeExpansionGraph(expansion),
            retrieval_graph=retrieval,
            answer_llm=FakeAnswerLLM(),
            reviewer_graph=reviewer or FakeReviewerGraph(),
        )

    def test_work_queue_skips_other_plans_and_keeps_indexes(self):
        queue = build_work_queue(expansion_result())
        self.assertEqual([item["entity_index"] for item in queue], [0, 2])
        self.assertEqual(queue[0]["entity"], ENTITY)
        self.assertEqual(queue[1]["entity"], SEARCH_ENTITY)

    def test_retrieves_each_entity_in_order(self):
        result = self._graph(expansion_result()).invoke({"question": "q"})["result"]
        self.assertEqual([r["entity_index"] for r in result["retrievals"]], [0, 2])
        self.assertEqual([r["intent"] for r in result["retrievals"]], ["calculate", "search"])
        self.assertEqual(result["retrievals"][0]["evidence_groups"][0]["operand_name"], "net_income")
        self.assertEqual(result["expansion"]["intent"], "calculate")
        self.assertEqual(len(result["generated_answers"]), 1)
        self.assertEqual(result["generated_answers"][0]["entity_index"], 2)
        self.assertEqual(result["answers"], ["Đây là câu trả lời được tổng hợp từ báo cáo."])
        self.assertEqual(result["answer"], "Đây là câu trả lời được tổng hợp từ báo cáo.")
        self.assertTrue(result["generated_answers"][0]["citations"])

    def test_other_intent_skips_retrieval(self):
        expansion = {"intent": "other", "direct_response": "Xin chào", "entities": [], "entity_plans": []}

        def fail(_):
            raise AssertionError("retrieval must not run")

        graph = self._graph(expansion, fetch=RunnableLambda(fail))
        result = graph.invoke({"question": "Xin chào"})["result"]
        self.assertEqual(result["retrievals"], [])
        self.assertEqual(result["direct_response"], "Xin chào")

    def test_review_requests_bounded_supplemental_retrieval(self):
        expansion = {
            "intent": "search",
            "direct_response": None,
            "entities": [SEARCH_ENTITY],
            "entity_plans": [SEARCH_PLAN],
        }

        class RecordingRetrieval:
            def __init__(self):
                self.calls = []

            def invoke(self, payload):
                self.calls.append(payload)
                return {
                    "result": {
                        "entity_index": payload["entity_index"],
                        "intent": "search",
                        "status": "retrieved",
                        "entity": payload["entity"],
                        "evidence_groups": [
                            {"chunks": [chunk("strategy", "Chiến lược tăng trưởng", [1.0, 0.0], "text")]}
                        ],
                    }
                }

        retrieval = RecordingRetrieval()
        reviewer = RetryReviewerGraph()
        graph = build_expansion_retrieval_graph(
            expansion_graph=FakeExpansionGraph(expansion),
            retrieval_graph=retrieval,
            answer_llm=FakeAnswerLLM(),
            reviewer_graph=reviewer,
        )

        result = graph.invoke({"question": "Chiến lược AAA là gì?"})["result"]

        self.assertEqual(len(retrieval.calls), 2)
        self.assertIn(
            "chiến lược tăng trưởng",
            retrieval.calls[1]["entity_plan"]["retrieval_plan"]["keywords"],
        )
        self.assertEqual([item["decision"] for item in result["reviewer_results"]], ["approved"])
        self.assertEqual(result["reviewer_results"][0]["review_round"], 1)
        self.assertEqual(len(result["generated_answers"]), 1)
        self.assertEqual(len(result["answers"]), 1)

    def test_review_stops_after_two_supplemental_retrieval_rounds(self):
        reviewer = RetryReviewerGraph(always_needs_retrieval=True)
        graph = self._graph(expansion_result(), reviewer=reviewer)

        result = graph.invoke({"question": "q"})["result"]

        self.assertEqual(len(reviewer.calls), 3)
        self.assertEqual(result["reviewer_results"][0]["decision"], "needs_retrieval")
        self.assertEqual(result["reviewer_results"][0]["review_round"], 2)
        self.assertEqual(result["answers"], [])
        self.assertIsNone(result["answer"])

    def test_failed_entity_does_not_stop_others(self):
        def flaky(payload):
            if payload["required_chunk_type"] == "text":
                raise RetrievalError("boom")
            return TABLE_ROWS

        result = self._graph(expansion_result(), fetch=RunnableLambda(flaky)).invoke({"question": "q"})["result"]
        statuses = {r["entity_index"]: r["status"] for r in result["retrievals"]}
        self.assertEqual(statuses, {0: "retrieved", 2: "failed"})
        self.assertIn("boom", result["retrievals"][1]["error"])

    def test_forwards_feedback_to_expansion(self):
        expansion = FakeExpansionGraph(expansion_result())
        graph = build_expansion_retrieval_graph(
            expansion_graph=expansion,
            retrieval_graph=build_retrieval_graph(embed=fake_embed(), fetch_chunks=fake_fetch({"table": TABLE_ROWS, "text": TEXT_ROWS})),
            answer_llm=FakeAnswerLLM(),
            reviewer_graph=FakeReviewerGraph(),
        )
        graph.invoke({"question": "q", "missing_fields": ["report_year"]})
        self.assertEqual(expansion.inputs[0]["missing_fields"], ["report_year"])

    def test_expansion_retrieval_pipeline_keeps_nested_retrieval_events(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            log_path = Path(temp_dir) / "log.json"
            with patch.object(run_log, "LOG_FILE", log_path):
                result = self._graph(expansion_result()).invoke({"question": "q"})
            log_data = json.loads(log_path.read_text(encoding="utf-8"))

        self.assertEqual(len(result["result"]["retrievals"]), 2)
        agents = {event["agent"] for event in log_data["events"]}
        self.assertIn("expansion_retrieval", agents)
        self.assertIn("retrieval", agents)
        logged_steps = {(event["agent"], event["step"], event["phase"]) for event in log_data["events"]}
        self.assertIn(("expansion_retrieval", "expand", "input"), logged_steps)
        self.assertIn(("expansion_retrieval", "retrieve_entity", "output"), logged_steps)
        self.assertIn(("answer_generation", "generate_answer", "input"), logged_steps)
        self.assertIn(("answer_generation", "generate_answer", "output"), logged_steps)
        self.assertIn(("retrieval", "retrieve_task", "output"), logged_steps)


if __name__ == "__main__":
    unittest.main()
