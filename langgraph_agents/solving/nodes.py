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
from langgraph_agents.solving.skills.input_normalization import (
    INPUT_NORMALIZATION_SYSTEM_PROMPT,
)
from langgraph_agents.solving.skills.operand_extraction import OPERAND_EXTRACTION_SYSTEM_PROMPT
from langgraph_agents.solving.state import SolvingState
from langgraph_agents.solving.validators import (
    SolvingError,
    validate_extraction,
    validate_input,
    validate_normalized_inputs,
    unsupported_financial_units,
)

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class SolvingDeps:
    llm: BaseChatModel


def _log_step(step: str, phase: str, details: Any) -> None:
    LOGGER.info(
        "[solving] step=%s phase=%s details=%s",
        step,
        phase,
        json.dumps(details, ensure_ascii=False, default=str, sort_keys=True),
    )


def _invoke_json(
    llm: BaseChatModel,
    prompt: str,
    payload: dict[str, Any],
    *,
    step: str,
) -> Any:
    _log_step(step, "llm_input", {"system_prompt": prompt, "payload": payload})
    try:
        message = llm.invoke(
            [
                SystemMessage(content=prompt),
                HumanMessage(content=json.dumps(payload, ensure_ascii=False, indent=2)),
            ]
        )
    except Exception as error:
        _log_step(step, "llm_error", {"error": str(error)})
        LOGGER.error("[solving] LLM call failed: %s", error)
        raise SolvingError(f"LLM call failed: {error}") from error
    content = message.content if isinstance(message.content, str) else json.dumps(message.content)
    _log_step(step, "llm_raw_output", content)
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
    try:
        response = json.loads(content)
    except json.JSONDecodeError as error:
        _log_step(step, "json_error", {"error": str(error), "content": content})
        raise SolvingError(f"LLM returned invalid JSON: {error}") from error
    _log_step(step, "llm_parsed_output", response)
    return response


def validate_and_initialize(state: SolvingState) -> dict[str, Any]:
    _log_step("validate_input", "input", dict(state))
    try:
        validated = validate_input(dict(state))
        if validated["retrieval_result"].get("status") not in {"retrieved", "needs_evidence"}:
            raise SolvingError(
                f"Unsupported retrieval status: {validated['retrieval_result'].get('status')!r}."
            )
    except SolvingError as error:
        _log_step("validate_input", "error", {"error": str(error)})
        raise
    _log_step("validate_input", "output", validated)
    return validated


def route_after_validation(state: SolvingState) -> str:
    route = "extract_operand"
    _log_step(
        "route_after_validation",
        "input",
        {"entity_index": state.get("entity_index"), "operand_count": len(state.get("operands", []))},
    )
    _log_step("route_after_validation", "output", {"next_node": route})
    return route


def _groups_for_operand(state: SolvingState, operand_name: str) -> list[dict[str, Any]]:
    return [
        group
        for group in state["retrieval_result"].get("evidence_groups", [])
        if isinstance(group, dict)
        and group.get("purpose") == "operand"
        and group.get("operand_name") == operand_name
    ]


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
    _log_step(
        f"extract_operand:{name}",
        "input",
        {
            "operand": operand,
            "entity": state["entity"],
            "evidence": chunks,
        },
    )
    if not chunks:
        result = {
            "operand_index": index + 1,
            "missing_operands": [*state.get("missing_operands", []), name],
        }
        _log_step(f"extract_operand:{name}", "output", result)
        return result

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
            "table_unit": chunk.get("table_unit"),
            "table_header": chunk.get("table_header"),
            "matched_table_rows": chunk.get("matched_table_rows"),
            "text": chunk.get("text"),
        }
        for chunk in chunks
    ]
    raw = _invoke_json(
        deps.llm,
        OPERAND_EXTRACTION_SYSTEM_PROMPT,
        {
            "entity": scope,
            "operand": {
                "name": name,
                "description": operand.get("description"),
            },
            "evidence": evidence,
        },
        step=f"extract_operand:{name}",
    )
    try:
        extracted = validate_extraction(raw, operand_name=name, chunks=chunks)
    except SolvingError as error:
        _log_step(f"extract_operand:{name}", "validation_error", {"error": str(error)})
        raise
    if extracted["status"] == "missing":
        result = {
            "operand_index": index + 1,
            "missing_operands": [*state.get("missing_operands", []), name],
        }
        _log_step(f"extract_operand:{name}", "output", result)
        return result
    if extracted["status"] == "ambiguous":
        ambiguous = {
            "operand_name": name,
            "reason": extracted["reason"],
        }
        result = {
            "operand_index": index + 1,
            "ambiguous_operands": [*state.get("ambiguous_operands", []), ambiguous],
        }
        _log_step(f"extract_operand:{name}", "output", result)
        return result

    chunk = extracted["chunk"]
    citation = {
        "operand_name": name,
        "value_text": extracted["value_text"],
        "evidence_id": extracted["evidence_id"],
        "table_unit": extracted["table_unit"],
        "source": chunk.get("source"),
        "page_start": chunk.get("page_start"),
        "page_end": chunk.get("page_end"),
        "report_year": chunk.get("report_year"),
        "reporting_period": chunk.get("reporting_period"),
        "report_type": chunk.get("report_type"),
    }
    result = {
        "operand_index": index + 1,
        "operand_values": {**state.get("operand_values", {}), name: extracted["value_text"]},
        "operand_units": {**state.get("operand_units", {}), name: extracted["table_unit"]},
        "citations": [*state.get("citations", []), citation],
    }
    _log_step(f"extract_operand:{name}", "output", result)
    return result


def route_after_operand(state: SolvingState) -> str:
    _log_step(
        "route_after_operand",
        "input",
        {
            "operand_index": state["operand_index"],
            "operand_count": len(state["operands"]),
            "missing_operands": state.get("missing_operands", []),
            "ambiguous_operands": state.get("ambiguous_operands", []),
        },
    )
    if state["operand_index"] < len(state["operands"]):
        route = "extract_operand"
    elif state.get("missing_operands") or state.get("ambiguous_operands"):
        route = "finalize"
    else:
        route = "normalize_inputs"
    _log_step(
        "route_after_operand",
        "output",
        {"operand_index": state["operand_index"], "next_node": route},
    )
    return route


def normalize_inputs(state: SolvingState, deps: SolvingDeps) -> dict[str, Any]:
    formula = state["entity_plan"]["formula_plan"]
    calculator = get_calculation_tool(formula["tool_name"])
    operands_by_name = {item["name"]: item for item in state["operands"]}
    calculator_spec = {
        "name": calculator.name,
        "description": calculator.description,
        "inputs": [
            {
                "name": argument_name,
                "description": operands_by_name[argument_name].get("description"),
                "expected_unit": operands_by_name[argument_name].get(
                    "expected_unit",
                    "Monetary amount in base currency units; use the same currency for all inputs.",
                ),
            }
            for argument_name in calculator.args
        ],
        "output_schema": {"type": "number", "unit": formula.get("result_unit")},
    }
    payload = {
        "metric": formula.get("display_name") or formula.get("metric"),
        "formula": formula.get("formula"),
        "calculator_tool": calculator_spec,
        "extracted_operands": [
            {
                "name": name,
                "description": operands_by_name[name].get("description"),
                "value_text": state["operand_values"].get(name),
                "table_unit": state["operand_units"].get(name),
                "evidence_id": next(
                    (
                        citation["evidence_id"]
                        for citation in state["citations"]
                        if citation["operand_name"] == name
                    ),
                    None,
                ),
            }
            for name in calculator.args
        ],
    }
    _log_step("normalize_inputs", "input", payload)
    unsupported_units = unsupported_financial_units(state["operand_units"])
    if unsupported_units:
        reason = "; ".join(
            f"{name}: {unit_error}" for name, unit_error in unsupported_units.items()
        )
        result = {
            "ambiguous_operands": [
                {
                    "operand_name": "calculator_inputs",
                    "reason": f"Cannot safely normalize source table units. {reason}",
                }
            ]
        }
        _log_step("normalize_inputs", "output", result)
        return result

    raw = _invoke_json(
        deps.llm,
        INPUT_NORMALIZATION_SYSTEM_PROMPT,
        payload,
        step="normalize_inputs",
    )
    try:
        validated = validate_normalized_inputs(
            raw,
            operand_values=state["operand_values"],
            operand_units=state["operand_units"],
            calculator_arguments=list(calculator.args),
        )
    except SolvingError as error:
        _log_step("normalize_inputs", "validation_error", {"error": str(error)})
        raise
    if validated["status"] == "ambiguous":
        result = {
            "ambiguous_operands": [
                {
                    "operand_name": "calculator_inputs",
                    "reason": validated["reason"],
                }
            ]
        }
        _log_step("normalize_inputs", "output", result)
        return result
    result = {"normalized_values": validated["normalized_values"]}
    _log_step("normalize_inputs", "output", {**result, "reason": validated["reason"]})
    return result


def route_after_normalization(state: SolvingState) -> str:
    _log_step(
        "route_after_normalization",
        "input",
        {"ambiguous_operands": state.get("ambiguous_operands", [])},
    )
    route = "finalize" if state.get("ambiguous_operands") else "calculate"
    _log_step("route_after_normalization", "output", {"next_node": route})
    return route


def calculate(state: SolvingState) -> dict[str, Any]:
    formula = state["entity_plan"]["formula_plan"]
    calculator = get_calculation_tool(formula["tool_name"])
    parsed_inputs = state["normalized_values"]
    _log_step("calculate", "input", {"tool": calculator.name, "inputs": parsed_inputs})
    try:
        value = calculator.invoke(parsed_inputs)
    except Exception as error:
        _log_step("calculate", "error", {"tool": calculator.name, "error": str(error)})
        LOGGER.error("[solving] Calculator %s failed: %s", calculator.name, error)
        raise SolvingError(f"Calculator {calculator.name!r} failed: {error}") from error
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        error = f"Calculator {calculator.name!r} returned a non-numeric result."
        _log_step("calculate", "error", {"tool": calculator.name, "error": error})
        raise SolvingError(error)
    result = {
        "status": "calculated",
        "calculated_value": float(value),
        "calculated_inputs": parsed_inputs,
    }
    _log_step("calculate", "output", result)
    return result


def finalize(state: SolvingState) -> dict[str, Any]:
    _log_step("finalize", "input", dict(state))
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
            "operand_units": state.get("operand_units") or {},
            "citations": state.get("citations") or [],
        }
        _log_step("finalize", "output", result)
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
            "operand_units": state.get("operand_units") or {},
            "citations": state.get("citations") or [],
        }
        _log_step("finalize", "output", result)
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
    result = {
        "entity_index": state["entity_index"],
        "status": "calculated",
        "answer": answer,
        "metric": metric,
        "value": value,
        "unit": unit,
        "operand_values": state["operand_values"],
        "operand_units": state["operand_units"],
        "calculator_inputs": state["calculated_inputs"],
        "citations": state["citations"],
        "missing_operands": [],
        "ambiguous_operands": [],
    }
    _log_step("finalize", "output", result)
    return {
        "result": result
    }


def make_deps(llm: BaseChatModel | None = None) -> SolvingDeps:
    return SolvingDeps(llm=llm or build_chat_model("solving", max_tokens=600))
