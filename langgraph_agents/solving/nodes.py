"""Node functions for the sequential Solving subgraph."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langgraph.graph import END

from langgraph_agents.shared.chat_model import build_chat_model
from langgraph_agents.solving.calculators import get_calculation_tool
from langgraph_agents.solving.skills.operand_extraction import OPERAND_EXTRACTION_SYSTEM_PROMPT
from langgraph_agents.solving.state import SolvingState
from langgraph_agents.solving.validators import (
    SolvingError,
    validate_extraction,
    validate_input,
)

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class SolvingDeps:
    llm: BaseChatModel


def _invoke_json(llm: BaseChatModel, prompt: str, payload: dict[str, Any]) -> Any:
    try:
        message = llm.invoke(
            [
                SystemMessage(content=prompt),
                HumanMessage(content=json.dumps(payload, ensure_ascii=False, indent=2)),
            ]
        )
    except Exception as error:
        LOGGER.error("[solving] LLM call failed: %s", error)
        raise SolvingError(f"LLM call failed: {error}") from error
    content = message.content if isinstance(message.content, str) else json.dumps(message.content)
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
    try:
        return json.loads(content)
    except json.JSONDecodeError as error:
        raise SolvingError(f"LLM returned invalid JSON: {error}") from error


def validate_and_initialize(state: SolvingState) -> dict[str, Any]:
    validated = validate_input(dict(state))
    if validated["retrieval_result"].get("status") not in {"retrieved", "needs_evidence"}:
        raise SolvingError(
            f"Unsupported retrieval status: {validated['retrieval_result'].get('status')!r}."
        )
    return validated


def route_after_validation(state: SolvingState) -> str:
    return "extract_operand"


def _groups_for_operand(state: SolvingState, operand_name: str) -> list[dict[str, Any]]:
    return [
        group
        for group in state["retrieval_result"].get("evidence_groups", [])
        if isinstance(group, dict)
        and group.get("purpose") == "operand"
        and group.get("operand_name") == operand_name
    ]


def _citation_text(chunk: dict[str, Any]) -> str:
    parts: list[str] = []
    text = chunk.get("text")
    if isinstance(text, str) and text:
        parts.append(text)
    header = chunk.get("table_header")
    if isinstance(header, list) and all(isinstance(cell, str) for cell in header):
        parts.append(" | ".join(header))
    rows = chunk.get("matched_table_rows")
    if isinstance(rows, list):
        for row in rows:
            if not isinstance(row, dict):
                continue
            label = row.get("label")
            columns = row.get("column_values")
            if not isinstance(label, str) or not isinstance(columns, list):
                continue
            values = [
                f"{item['column']}: {item['value']}"
                for item in columns
                if isinstance(item, dict)
                and isinstance(item.get("column"), str)
                and isinstance(item.get("value"), str)
            ]
            if values:
                parts.append(" | ".join([label, *values]))
            else:
                cells = row.get("cells")
                if isinstance(cells, list) and all(isinstance(cell, str) for cell in cells):
                    parts.append(" | ".join([label, *cells]))
    return "\n".join(dict.fromkeys(parts))


def extract_operand(state: SolvingState, deps: SolvingDeps) -> dict[str, Any]:
    index = state["operand_index"]
    operand = state["operands"][index]
    name = operand["name"]
    groups = _groups_for_operand(state, name)
    chunks = [
        chunk
        for group in groups
        for chunk in group.get("chunks", [])
        if isinstance(chunk, dict) and isinstance(chunk.get("chunk_id"), str)
    ]
    if not chunks:
        return {
            "operand_index": index + 1,
            "missing_operands": [*state.get("missing_operands", []), name],
        }

    scope = {
        key: state["entity"].get(key)
        for key in ("company_code", "company_name", "report_year", "reporting_period", "report_type")
    }
    evidence = [
        {
            "evidence_id": chunk["chunk_id"],
            "source": chunk.get("source"),
            "page_start": chunk.get("page_start"),
            "page_end": chunk.get("page_end"),
            "report_year": chunk.get("report_year"),
            "reporting_period": chunk.get("reporting_period"),
            "report_type": chunk.get("report_type"),
            "table_header": chunk.get("table_header"),
            "citation_text": _citation_text(chunk),
        }
        for chunk in chunks
    ]
    formula = state["entity_plan"]["formula_plan"]
    raw = _invoke_json(
        deps.llm,
        OPERAND_EXTRACTION_SYSTEM_PROMPT,
        {
            "question": state["question"],
            "entity": scope,
            "metric": formula.get("display_name") or formula.get("metric"),
            "operand": {
                "name": name,
                "description": operand.get("description"),
            },
            "evidence": evidence,
        },
    )
    extracted = validate_extraction(raw, operand_name=name, chunks=chunks)
    if extracted["status"] == "missing":
        return {
            "operand_index": index + 1,
            "missing_operands": [*state.get("missing_operands", []), name],
        }
    if extracted["status"] == "ambiguous":
        ambiguous = {
            "operand_name": name,
            "reason": extracted["reason"],
        }
        return {
            "operand_index": index + 1,
            "ambiguous_operands": [*state.get("ambiguous_operands", []), ambiguous],
        }

    chunk = extracted["chunk"]
    citation = {
        "operand_name": name,
        "value": extracted["value"],
        "value_text": extracted["value_text"],
        "evidence_id": extracted["evidence_id"],
        "quote": extracted["quote"],
        "source": chunk.get("source"),
        "page_start": chunk.get("page_start"),
        "page_end": chunk.get("page_end"),
        "report_year": chunk.get("report_year"),
        "reporting_period": chunk.get("reporting_period"),
        "report_type": chunk.get("report_type"),
    }
    return {
        "operand_index": index + 1,
        "operand_values": {**state.get("operand_values", {}), name: extracted["value"]},
        "citations": [*state.get("citations", []), citation],
    }


def route_after_operand(state: SolvingState) -> str:
    if state["operand_index"] < len(state["operands"]):
        return "extract_operand"
    if state.get("missing_operands"):
        return "finalize"
    if state.get("ambiguous_operands"):
        return "finalize"
    return "calculate"


def calculate(state: SolvingState) -> dict[str, Any]:
    formula = state["entity_plan"]["formula_plan"]
    calculator = get_calculation_tool(formula["tool_name"])
    try:
        value = calculator.invoke(state["operand_values"])
    except Exception as error:
        LOGGER.error("[solving] Calculator %s failed: %s", calculator.name, error)
        raise SolvingError(f"Calculator {calculator.name!r} failed: {error}") from error
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SolvingError(f"Calculator {calculator.name!r} returned a non-numeric result.")
    return {"status": "calculated", "calculated_value": float(value)}


def finalize(state: SolvingState) -> dict[str, Any]:
    formula = state["entity_plan"]["formula_plan"]
    entity = state["entity"]
    status = state.get("status")
    if status == "needs_data" or state.get("missing_operands"):
        result = {
            "entity_index": state["entity_index"],
            "status": "needs_data",
            "answer": None,
            "metric": formula.get("display_name") or formula.get("metric"),
            "missing_operands": list(dict.fromkeys(state.get("missing_operands") or [])),
            "ambiguous_operands": state.get("ambiguous_operands") or [],
            "operand_values": state.get("operand_values") or {},
            "citations": state.get("citations") or [],
        }
        return {"result": result}
    if state.get("ambiguous_operands"):
        result = {
            "entity_index": state["entity_index"],
            "status": "ambiguous",
            "answer": None,
            "metric": formula.get("display_name") or formula.get("metric"),
            "missing_operands": [],
            "ambiguous_operands": state["ambiguous_operands"],
            "operand_values": state.get("operand_values") or {},
            "citations": state.get("citations") or [],
        }
        return {"result": result}

    value = state["calculated_value"]
    unit = formula.get("result_unit") or ""
    metric = formula.get("display_name") or formula.get("metric") or "chỉ số tài chính"
    company = entity.get("company_name") or entity.get("company_code") or "doanh nghiệp"
    period = entity.get("report_year")
    period_text = f" năm {period}" if period is not None else ""
    if unit == "%":
        formatted_value = f"{value:.2f}%"
    elif unit == "ngày":
        formatted_value = f"{value:.2f} ngày"
    elif unit == "lần":
        formatted_value = f"{value:.4f} lần"
    else:
        formatted_value = f"{value:.4f} {unit}".strip()
    answer = f"{metric} của {company}{period_text} là {formatted_value}."
    return {
        "result": {
            "entity_index": state["entity_index"],
            "status": "calculated",
            "answer": answer,
            "metric": metric,
            "value": value,
            "unit": unit,
            "operand_values": state["operand_values"],
            "citations": state["citations"],
            "missing_operands": [],
            "ambiguous_operands": [],
        }
    }


def make_deps(llm: BaseChatModel | None = None) -> SolvingDeps:
    return SolvingDeps(llm=llm or build_chat_model("solving", max_tokens=600))
