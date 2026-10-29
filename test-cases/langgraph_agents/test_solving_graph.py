"""Tests for the sequential LangGraph Solving subgraph."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR))

from langgraph_agents.solving.graph import build_solving_graph, solve_entity  # noqa: E402
from langgraph_agents.solving import run_log  # noqa: E402
from langgraph_agents.solving.validators import SolvingError  # noqa: E402
from langgraph_agents.expansion.formula_registry import get_formula_plan  # noqa: E402


class FakeLLM:
    def __init__(self, values=None):
        self.values = values or {}
        self.calls = []
        self.last_payload = "{}"
        self.last_prompt = ""
        self.extraction_payloads = []
        self.extraction_prompts = []
        self.normalization_payload = {}
        self.normalization_prompt = ""

    def invoke(self, messages):
        payload = json.loads(messages[1].content)
        self.last_payload = messages[1].content
        self.last_prompt = messages[0].content
        if "calculator_tool" in payload:
            self.calls.append("normalize_inputs")
            self.normalization_payload = payload
            self.normalization_prompt = messages[0].content
            normalized_values = {}
            normalized_units = {}
            multipliers = {
                "VND": Decimal(1),
                "Triệu VND": Decimal(1_000_000),
                "Tỷ VND": Decimal(1_000_000_000),
                "USD": Decimal(1),
                "Thousand USD": Decimal(1_000),
                "Million USD": Decimal(1_000_000),
                "Billion USD": Decimal(1_000_000_000),
            }
            for item in payload["extracted_operands"]:
                unit = item["table_unit"]
                currency = "USD" if "USD" in unit else "VND"
                normalized_values[item["name"]] = str(
                    Decimal(item["value_text"]) * multipliers[unit]
                )
                normalized_units[item["name"]] = currency
            return AIMessage(
                content=json.dumps(
                    {
                        "status": "ready",
                        "normalized_values": normalized_values,
                        "normalized_units": normalized_units,
                        "reason": "Đã đổi scale theo table_unit và giữ nguyên currency.",
                    },
                    ensure_ascii=False,
                )
            )

        operand = payload["operand"]["name"]
        self.calls.append(operand)
        self.extraction_payloads.append(payload)
        self.extraction_prompts.append(messages[0].content)
        source_unit = payload["evidence"][0]["table_unit"]
        response = {
            "status": "found",
            "value_text": str(self.values[operand]),
            "evidence_id": f"evidence-{operand}",
            "table_unit": source_unit,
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
    operands = get_formula_plan("roe")["operands"]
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
                "table_unit": "VND",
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
    def setUp(self):
        self._log_temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._log_temp_dir.cleanup)
        self._log_path_patch = patch.object(
            run_log, "LOG_FILE", Path(self._log_temp_dir.name) / "log.json"
        )
        self._log_path_patch.start()
        self.addCleanup(self._log_path_patch.stop)

    def test_extracts_operands_sequentially_then_calculates(self):
        payload, values = roe_inputs()
        llm = FakeLLM(values)
        result = solve_entity(**payload, llm=llm)

        self.assertEqual(
            llm.calls,
            ["net_income", "beginning_equity", "ending_equity", "normalize_inputs"],
        )
        self.assertEqual(result["status"], "calculated")
        self.assertEqual(result["value"], 10.0)
        self.assertEqual(result["unit"], "%")
        self.assertEqual(result["operand_values"], {key: str(value) for key, value in values.items()})
        self.assertEqual(result["calculator_inputs"], values)
        self.assertEqual(result["operand_units"], {key: "VND" for key in values})
        calculator_spec = llm.normalization_payload["calculator_tool"]
        self.assertEqual(calculator_spec["name"], "calculate_roe")
        self.assertIn("base unit", calculator_spec["description"])
        self.assertEqual(
            {item["name"] for item in calculator_spec["inputs"]},
            {"net_income", "beginning_equity", "ending_equity"},
        )
        equity_inputs = {
            item["name"]: item for item in calculator_spec["inputs"]
            if item["name"] in {"beginning_equity", "ending_equity"}
        }
        for item in equity_inputs.values():
            self.assertIn("Tổng vốn chủ sở hữu", item["description"])
            self.assertIn("mã 410", item["description"])
            self.assertIn("không", item["description"])
            self.assertIn("base currency", item["expected_unit"])
        self.assertTrue(all("calculator_tool" not in payload for payload in llm.extraction_payloads))
        self.assertTrue(all("accounting definition" in prompt for prompt in llm.extraction_prompts))
        self.assertIn("calculator_tool", llm.normalization_payload)
        self.assertIn("calculator specification", llm.normalization_prompt)
        self.assertEqual(len(result["citations"]), 3)
        self.assertEqual(result["metric"], "ROE")
        self.assertNotIn("answer", result)

    def test_missing_operand_returns_needs_data_and_still_processes_other_operands(self):
        payload, values = roe_inputs(missing={"ending_equity"})
        llm = FakeLLM(values)
        result = solve_entity(**payload, llm=llm)

        self.assertEqual(llm.calls, ["net_income", "beginning_equity"])
        self.assertEqual(result["status"], "needs_data")
        self.assertEqual(result["missing_operands"], ["ending_equity"])
        self.assertNotIn("answer", result)

    def test_compiled_graph_contains_sequential_extraction_and_calculation_nodes(self):
        payload, _ = roe_inputs()
        graph = build_solving_graph(llm=FakeLLM({"net_income": 10, "beginning_equity": 80, "ending_equity": 120}))
        self.assertTrue(
            {"validate_input", "extract_operand", "normalize_inputs", "calculate", "finalize"}
            <= set(graph.get_graph().nodes)
        )
        self.assertEqual(graph.invoke(payload)["result"]["status"], "calculated")

    def test_rejects_formula_plan_that_does_not_match_calculator_arguments(self):
        payload, _ = roe_inputs()
        payload["entity_plan"]["formula_plan"]["tool_name"] = "calculate_current_ratio"
        with self.assertRaises(SolvingError):
            solve_entity(**payload, llm=FakeLLM())

    def test_rejects_evidence_id_not_found_in_operand_evidence(self):
        payload, values = roe_inputs()

        class InvalidEvidenceIdLLM(FakeLLM):
            def invoke(self, messages):
                result = json.loads(super().invoke(messages).content)
                result["evidence_id"] = "unknown-chunk"
                return AIMessage(content=json.dumps(result))

        with self.assertRaisesRegex(SolvingError, "not part of operand"):
            solve_entity(**payload, llm=InvalidEvidenceIdLLM(values))

    def test_rejects_noncanonical_normalized_number(self):
        payload, values = roe_inputs()

        class InvalidNumberTextLLM(FakeLLM):
            def invoke(self, messages):
                result = json.loads(super().invoke(messages).content)
                if result["status"] == "found":
                    result["value_text"] = "1,234.50"
                return AIMessage(content=json.dumps(result))

        with self.assertRaisesRegex(SolvingError, "canonical numeric text"):
            solve_entity(**payload, llm=InvalidNumberTextLLM(values))
        log_data = json.loads(run_log.LOG_FILE.read_text(encoding="utf-8"))
        raw_output = next(
            event["details"]
            for event in log_data["events"]
            if event["step"] == "extract_operand:net_income"
            and event["phase"] == "llm_raw_output"
        )
        self.assertEqual(json.loads(raw_output)["value_text"], "1,234.50")
        self.assertIn(
            ("extract_operand:net_income", "validation_error"),
            {(event["step"], event["phase"]) for event in log_data["events"]},
        )

    def test_accepts_structured_table_citation_without_verbatim_quote(self):
        payload, values = roe_inputs()
        chunk = payload["retrieval_result"]["evidence_groups"][0]["chunks"][0]
        chunk["text"] = "<table><tr><td>Lợi nhuận sau thuế</td><td>10</td></tr></table>"
        chunk["table_unit"] = "VND"
        chunk["table_header"] = ["Chỉ tiêu", "Năm nay"]
        chunk["matched_table_rows"] = [
            {
                "code": "60",
                "label": "Lợi nhuận sau thuế",
                "cells": ["10"],
                "column_values": [{"column": "Năm nay", "value": "10"}],
            }
        ]
        result = solve_entity(**payload, llm=FakeLLM(values))

        self.assertEqual(result["status"], "calculated")
        self.assertNotIn("quote", result["citations"][0])

    def test_normalizes_table_unit_to_base_currency_before_calculation(self):
        payload, values = roe_inputs()
        for group in payload["retrieval_result"]["evidence_groups"]:
            group["chunks"][0]["table_unit"] = "Triệu VND"
        result = solve_entity(**payload, llm=FakeLLM(values))

        self.assertEqual(result["status"], "calculated")
        self.assertEqual(result["value"], 10.0)
        self.assertEqual(result["operand_values"]["net_income"], "10")
        self.assertEqual(result["calculator_inputs"]["net_income"], 10_000_000)
        self.assertEqual(result["citations"][0]["table_unit"], "Triệu VND")

    def test_unsupported_source_unit_returns_ambiguous_during_normalization(self):
        payload, values = roe_inputs()
        for group in payload["retrieval_result"]["evidence_groups"]:
            group["chunks"][0]["table_unit"] = "Thousand VND"
        llm = FakeLLM(values)

        result = solve_entity(**payload, llm=llm)

        self.assertEqual(result["status"], "ambiguous")
        self.assertEqual(
            result["ambiguous_operands"][0]["operand_name"],
            "calculator_inputs",
        )
        self.assertIn("Thousand VND", result["ambiguous_operands"][0]["reason"])
        self.assertEqual(llm.calls, ["net_income", "beginning_equity", "ending_equity"])

    def test_llm_can_correct_ocr_without_converting_source_unit_scale(self):
        payload, values = roe_inputs()
        payload["retrieval_result"]["evidence_groups"][0]["chunks"][0]["text"] = (
            "<table><tr><td>Lợi nhuận sau thuế</td><td>l0O</td></tr></table>"
        )

        class OcrCorrectionLLM(FakeLLM):
            def invoke(self, messages):
                response = json.loads(super().invoke(messages).content)
                if response.get("evidence_id") == "evidence-net_income":
                    response["value_text"] = "100"
                return AIMessage(content=json.dumps(response, ensure_ascii=False))

        result = solve_entity(**payload, llm=OcrCorrectionLLM(values))

        self.assertEqual(result["status"], "calculated")
        self.assertEqual(result["operand_values"]["net_income"], "100")
        self.assertEqual(result["calculator_inputs"]["net_income"], 100.0)

    def test_rejects_mixed_currency_calculator_inputs(self):
        payload, values = roe_inputs()
        payload["retrieval_result"]["evidence_groups"][1]["chunks"][0]["table_unit"] = "USD"
        with self.assertRaisesRegex(SolvingError, "incompatible currencies"):
            solve_entity(**payload, llm=FakeLLM(values))

    def test_uses_llm_normalized_value_without_recomputing_scale_conversion(self):
        payload, values = roe_inputs()

        class IncorrectNormalizationLLM(FakeLLM):
            def invoke(self, messages):
                payload = json.loads(messages[1].content)
                if "calculator_tool" not in payload:
                    return super().invoke(messages)
                response = json.loads(super().invoke(messages).content)
                response["normalized_values"]["net_income"] = "11"
                return AIMessage(content=json.dumps(response))

        result = solve_entity(**payload, llm=IncorrectNormalizationLLM(values))

        self.assertEqual(result["status"], "calculated")
        self.assertEqual(result["calculator_inputs"]["net_income"], 11.0)

    def test_ambiguous_normalization_does_not_call_calculator(self):
        payload, values = roe_inputs()

        class AmbiguousNormalizationLLM(FakeLLM):
            def invoke(self, messages):
                payload = json.loads(messages[1].content)
                if "calculator_tool" not in payload:
                    return super().invoke(messages)
                self.calls.append("normalize_inputs")
                return AIMessage(
                    content=json.dumps(
                        {
                            "status": "ambiguous",
                            "normalized_values": None,
                            "normalized_units": None,
                            "reason": "Không thể quy đổi các đơn vị nguồn an toàn.",
                        },
                        ensure_ascii=False,
                    )
                )

        result = solve_entity(**payload, llm=AmbiguousNormalizationLLM(values))

        self.assertEqual(result["status"], "ambiguous")
        self.assertEqual(result["ambiguous_operands"][0]["operand_name"], "calculator_inputs")
        self.assertNotIn("calculator_inputs", result)

    def test_logs_input_and_output_for_each_solving_step(self):
        payload, values = roe_inputs()
        with tempfile.TemporaryDirectory() as temp_dir:
            log_path = Path(temp_dir) / "log.json"
            with patch.object(run_log, "LOG_FILE", log_path):
                with self.assertNoLogs("langgraph_agents.solving.nodes", level="INFO"):
                    solve_entity(**payload, llm=FakeLLM(values))
                    first_run_id = json.loads(log_path.read_text(encoding="utf-8"))["run_id"]
                    solve_entity(**payload, llm=FakeLLM(values))

            log_text = log_path.read_text(encoding="utf-8")
            log_data = json.loads(log_text)

        self.assertEqual(log_data["format_version"], 2)
        self.assertEqual(log_data["status"], "completed")
        self.assertNotEqual(log_data["run_id"], first_run_id)
        logged_steps = {(event["step"], event["phase"]) for event in log_data["events"]}
        self.assertIn(("validate_input", "input"), logged_steps)
        self.assertIn(("extract_operand:net_income", "input"), logged_steps)
        self.assertIn(("extract_operand:net_income", "output"), logged_steps)
        self.assertIn(("extract_operand:net_income", "llm_raw_output"), logged_steps)
        self.assertIn(("normalize_inputs", "input"), logged_steps)
        self.assertIn(("calculate", "output"), logged_steps)
        self.assertIn(("finalize", "output"), logged_steps)
        raw_output = next(
            event["details"]
            for event in log_data["events"]
            if event["step"] == "extract_operand:net_income"
            and event["phase"] == "llm_raw_output"
        )
        self.assertEqual(
            json.loads(raw_output)["value_text"],
            "10",
        )
        self.assertTrue(
            all(
                event["phase"]
                in {
                    "input",
                    "output",
                    "llm_raw_output",
                    "llm_error",
                    "json_error",
                    "validation_error",
                }
                for event in log_data["events"]
            )
        )
        self.assertTrue(log_text.startswith("{\n  "))

    def test_direct_graph_invoke_writes_solving_log(self):
        payload, values = roe_inputs()
        with tempfile.TemporaryDirectory() as temp_dir:
            log_path = Path(temp_dir) / "log.json"
            with patch.object(run_log, "LOG_FILE", log_path):
                result = build_solving_graph(llm=FakeLLM(values)).invoke(payload)

            log_data = json.loads(log_path.read_text(encoding="utf-8"))

        self.assertEqual(result["result"]["status"], "calculated")
        self.assertEqual(log_data["status"], "completed")
        self.assertIn(
            ("calculate", "output"),
            {(event["step"], event["phase"]) for event in log_data["events"]},
        )

    def test_empty_solving_session_does_not_overwrite_latest_log(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            log_path = Path(temp_dir) / "log.json"
            log_path.write_text('{"run_id":"previous"}\n', encoding="utf-8")
            with patch.object(run_log, "LOG_FILE", log_path):
                with run_log.solving_log_session():
                    pass

            self.assertEqual(log_path.read_text(encoding="utf-8"), '{"run_id":"previous"}\n')


if __name__ == "__main__":
    unittest.main()
