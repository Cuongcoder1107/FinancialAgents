"""Tests for the LangGraph Expansion subgraph (fake LLM + fake tools, no network)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR))

from langgraph_agents.expansion.graph import build_expansion_graph, expand_query  # noqa: E402
from langgraph_agents.expansion.tools import get_formula_plan_for_metric  # noqa: E402
from langgraph_agents.expansion.validators import QueryExpansionError  # noqa: E402
from langgraph_agents.solving import run_log  # noqa: E402


class FakeLLM:
    """Dispatch scripted JSON replies by system-prompt marker."""

    def __init__(self, extraction, plans=None, resolution=None):
        self.extraction = list(extraction) if isinstance(extraction, list) else [extraction]
        self.plans = plans or {}
        self.resolution = resolution
        self.calls: list[tuple[str, str]] = []

    def invoke(self, messages):
        system, user = messages[0].content, messages[1].content
        from langgraph_agents.expansion.skills.company_resolution import COMPANY_RESOLUTION_SYSTEM_PROMPT
        from langgraph_agents.expansion.skills.entity_planning import ENTITY_PLANNING_SYSTEM_PROMPT

        if system.startswith(ENTITY_PLANNING_SYSTEM_PROMPT):
            entity = json.loads(user)["entity"]
            reply = self.plans[entity["company_code"] or entity["company_name"]]
            kind = "plan"
        elif system == COMPANY_RESOLUTION_SYSTEM_PROMPT:
            reply, kind = self.resolution, "resolve"
        else:
            reply = self.extraction.pop(0) if len(self.extraction) > 1 else self.extraction[0]
            kind = "extract"
        self.calls.append((kind, user))
        return AIMessage(content=reply if isinstance(reply, str) else json.dumps(reply))


def scope(code=None, name=None, year=2023):
    return {
        "company_code": code,
        "company_name": name,
        "report_year": year,
        "reporting_period": "annual",
        "report_type": "consolidated",
    }


ROE_PLAN = {
    "intent": "calculate",
    "metric_key": "roe",
    "search_focus": "ROE",
    "keywords": ["lợi nhuận sau thuế", "vốn chủ sở hữu"],
    "reason": "calc",
}
SEARCH_PLAN = {
    "intent": "search",
    "metric_key": None,
    "search_focus": "chiến lược kinh doanh",
    "keywords": ["chiến lược"],
    "reason": "text",
}

tools = {
    "lookup_by_symbol": RunnableLambda(lambda p: {"company_name": f"Cong ty {p['stock_symbol']}"}),
    "search_candidates": RunnableLambda(lambda p: []),
}


class ExpansionGraphTests(unittest.TestCase):
    def setUp(self):
        self._log_temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._log_temp_dir.cleanup)
        self._log_path_patch = patch.object(
            run_log, "LOG_FILE", Path(self._log_temp_dir.name) / "log.json"
        )
        self._log_path_patch.start()
        self.addCleanup(self._log_path_patch.stop)

    def test_direct_graph_invoke_logs_each_expansion_step(self):
        llm = FakeLLM(
            {"entities": [scope("VNM")], "direct_response": None},
            plans={"VNM": ROE_PLAN},
        )
        graph = build_expansion_graph(llm=llm, **tools)
        payload = {
            "question": "ROE VNM 2023",
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            log_path = Path(temp_dir) / "log.json"
            with patch.object(run_log, "LOG_FILE", log_path):
                result = graph.invoke(payload)
            log_data = json.loads(log_path.read_text(encoding="utf-8"))

        self.assertEqual(result["result"]["intent"], "calculate")
        events = log_data["events"]
        self.assertIn("expansion", {event["agent"] for event in events})
        logged_steps = {(event["step"], event["phase"]) for event in events}
        self.assertIn(("extract_entities", "input"), logged_steps)
        self.assertIn(("extract_entities", "output"), logged_steps)
        self.assertIn(("resolve_companies", "input"), logged_steps)
        self.assertIn(("plan_entity", "output"), logged_steps)
        self.assertIn(("finalize", "output"), logged_steps)

    def test_other_intent_returns_direct_response(self):
        llm = FakeLLM({"entities": [], "direct_response": "Xin chào"})
        result = expand_query("Xin chào", llm=llm, **tools)
        self.assertEqual(result["intent"], "other")
        self.assertEqual(result["direct_response"], "Xin chào")
        self.assertEqual(result["entities"], [])

    def test_fan_out_plans_each_entity(self):
        llm = FakeLLM(
            {"entities": [scope("VNM"), scope("FPT")], "direct_response": None},
            plans={"VNM": ROE_PLAN, "FPT": SEARCH_PLAN},
        )
        result = expand_query("So sánh ROE VNM và chiến lược FPT năm 2023", llm=llm, **tools)
        self.assertEqual(result["intent"], "calculate")
        self.assertEqual([p["entity_index"] for p in result["entity_plans"]], [0, 1])
        self.assertTrue(result["entities"][0]["need_calculate"])
        self.assertFalse(result["entities"][1]["need_calculate"])
        self.assertEqual(result["entities"][0]["company_name"], "Cong ty VNM")
        self.assertEqual(result["entity_plans"][0]["formula_plan"]["metric"], "roe")

    def test_retry_replanning_uses_review_feedback_without_changing_entity_scope(self):
        llm = FakeLLM(
            {"entities": [], "direct_response": None},
            plans={"VNM": ROE_PLAN},
        )
        graph = build_expansion_graph(llm=llm, **tools)
        entity = {
            **scope("VNM"),
            "key": {"semantic_query": "ROE", "keywords": ["ROE"]},
            "need_calculate": True,
        }
        from langgraph_agents.expansion.tools import get_formula_plan_for_metric

        original_formula = get_formula_plan_for_metric.invoke({"metric_key": "roe"})
        previous_plan = {
            "entity_index": 0,
            "intent": "calculate",
            "metric_key": "roe",
            "formula_plan": original_formula,
            "retrieval_plan": {
                "semantic_query": "ROE",
                "keywords": ["ROE"],
                "required_chunk_type": "table",
            },
        }
        feedback = [
            {
                "category": "missing_evidence",
                "code": "missing_operand",
                "operand_name": "ending_equity",
                "search_hints": ["vốn chủ sở hữu số đầu kỳ"],
            }
        ]

        output = graph.invoke(
            {
                "question": "ROE VNM 2023",
                "review_feedback": feedback,
                "review_entity": entity,
                "review_entity_plan": previous_plan,
                "review_entity_index": 0,
            }
        )["result"]

        planning_payload = json.loads(next(user for kind, user in llm.calls if kind == "plan"))
        self.assertEqual(planning_payload["review_feedback"], feedback)
        self.assertEqual(output["entity"], entity)
        self.assertEqual(output["entity_plan"]["entity_index"], 0)
        self.assertEqual(output["entity_plan"]["intent"], "calculate")
        self.assertEqual(output["entity_plan"]["metric_key"], "roe")
        self.assertEqual(
            output["entity_plan"]["formula_plan"]["metric"],
            original_formula["metric"],
        )
        ending_equity = next(
            operand
            for operand in output["entity_plan"]["formula_plan"]["operands"]
            if operand["name"] == "ending_equity"
        )
        self.assertIn("vốn chủ sở hữu số đầu kỳ", ending_equity["search_terms"])

    def test_extraction_retries_after_invalid_output(self):
        llm = FakeLLM(["not json", {"entities": [scope("VNM")], "direct_response": None}], plans={"VNM": ROE_PLAN})
        result = expand_query("ROE VNM 2023", llm=llm, **tools)
        self.assertEqual(result["intent"], "calculate")
        self.assertEqual(sum(1 for kind, _ in llm.calls if kind == "extract"), 2)

    def test_extraction_fails_after_max_retries(self):
        llm = FakeLLM("not json")
        with self.assertRaises(QueryExpansionError):
            expand_query("ROE VNM 2023", llm=llm, max_retries=1, **tools)
        self.assertEqual(sum(1 for kind, _ in llm.calls if kind == "extract"), 2)

    def test_name_resolution_uses_candidates_and_llm_selection(self):
        llm = FakeLLM(
            {"entities": [scope(name="Vinamilk")], "direct_response": None},
            plans={"VNM": ROE_PLAN},
            resolution={"company_code": "VNM", "company_name": "Vinamilk JSC"},
        )
        search = RunnableLambda(lambda p: [{"company_name": "Vinamilk JSC", "stock_symbol": "VNM"}])
        result = expand_query(
            "ROE của Vinamilk 2023",
            llm=llm,
            lookup_by_symbol=tools["lookup_by_symbol"],
            search_candidates=search,
        )
        self.assertEqual(result["entities"][0]["company_code"], "VNM")

    def test_graph_is_a_compiled_langgraph_with_expected_nodes(self):
        graph = build_expansion_graph(llm=FakeLLM({"entities": [], "direct_response": "x"}), **tools)
        nodes = set(graph.get_graph().nodes)
        self.assertTrue({"extract_entities", "resolve_companies", "plan_entity", "finalize"} <= nodes)

    def test_formula_tool_is_a_langchain_tool(self):
        plan = get_formula_plan_for_metric.invoke({"metric_key": "roe"})
        self.assertEqual(plan["metric"], "roe")

    def test_metric_keys_are_passed_with_meanings_to_planning_prompt(self):
        llm = FakeLLM(
            {"entities": [scope("VNM")], "direct_response": None},
            plans={"VNM": ROE_PLAN},
        )

        expand_query("ROE VNM 2023", llm=llm, **tools)

        planning_input = json.loads(next(user for kind, user in llm.calls if kind == "plan"))
        metrics = planning_input["supported_metrics"]
        roe = next(metric for metric in metrics if metric["metric_key"] == "roe")
        self.assertEqual(
            roe["meaning"],
            "Đo lường lợi nhuận tạo ra trên vốn chủ sở hữu của cổ đông.",
        )
        self.assertIn("net_working_capital", {metric["metric_key"] for metric in metrics})


if __name__ == "__main__":
    unittest.main()
