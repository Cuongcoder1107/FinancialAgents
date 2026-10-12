"""Input and extraction validation for the Solving subgraph."""

from __future__ import annotations

import math
import re
from typing import Any

from langgraph_agents.solving.calculators import get_calculation_tool


class SolvingError(RuntimeError):
    """Raised when Solving input or an LLM extraction is invalid."""


def validate_input(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise SolvingError("Solving input must be an object.")
    question = payload.get("question")
    entity_index = payload.get("entity_index")
    entity = payload.get("entity")
    entity_plan = payload.get("entity_plan")
    retrieval_result = payload.get("retrieval_result")

    if not isinstance(question, str) or not question.strip():
        raise SolvingError("question must be a non-empty string.")
    if isinstance(entity_index, bool) or not isinstance(entity_index, int) or entity_index < 0:
        raise SolvingError("entity_index must be a non-negative integer.")
    if not isinstance(entity, dict):
        raise SolvingError("entity must be an object.")
    if not isinstance(entity_plan, dict) or entity_plan.get("intent") != "calculate":
        raise SolvingError("entity_plan must be a calculate plan.")
    formula_plan = entity_plan.get("formula_plan")
    if not isinstance(formula_plan, dict):
        raise SolvingError("entity_plan.formula_plan must be an object.")
    tool_name = formula_plan.get("tool_name")
    if not isinstance(tool_name, str) or not tool_name:
        raise SolvingError("formula_plan.tool_name must be a non-empty string.")
    try:
        calculator = get_calculation_tool(tool_name)
    except ValueError as error:
        raise SolvingError(str(error)) from error
    operands = formula_plan.get("operands")
    if not isinstance(operands, list) or not operands:
        raise SolvingError("formula_plan.operands must be a non-empty list.")
    operand_names: list[str] = []
    for index, operand in enumerate(operands):
        if not isinstance(operand, dict):
            raise SolvingError(f"formula_plan.operands[{index}] must be an object.")
        name = operand.get("name")
        if not isinstance(name, str) or not name.strip():
            raise SolvingError(f"formula_plan.operands[{index}].name must be a non-empty string.")
        if name in operand_names:
            raise SolvingError(f"Duplicate formula operand: {name!r}.")
        operand_names.append(name)

    calculator_arguments = set(calculator.args)
    if calculator_arguments != set(operand_names):
        raise SolvingError(
            f"Formula operands do not match calculator arguments for {tool_name!r}: "
            f"operands={sorted(operand_names)}, calculator={sorted(calculator_arguments)}."
        )
    if not isinstance(retrieval_result, dict):
        raise SolvingError("retrieval_result must be an object.")
    if retrieval_result.get("entity_index") != entity_index:
        raise SolvingError("retrieval_result.entity_index does not match entity_index.")
    if retrieval_result.get("status") == "failed":
        raise SolvingError("Cannot solve an entity whose retrieval failed.")
    retrieved_entity = retrieval_result.get("entity")
    if isinstance(retrieved_entity, dict):
        scope_fields = (
            "company_code",
            "company_name",
            "report_year",
            "reporting_period",
            "report_type",
        )
        if any(retrieved_entity.get(field) != entity.get(field) for field in scope_fields):
            raise SolvingError("retrieval_result.entity does not match the supplied entity.")
    groups = retrieval_result.get("evidence_groups")
    if not isinstance(groups, list):
        raise SolvingError("retrieval_result.evidence_groups must be a list.")

    return {
        "question": question.strip(),
        "entity_index": entity_index,
        "entity": entity,
        "entity_plan": entity_plan,
        "retrieval_result": retrieval_result,
        "operands": operands,
        "operand_index": 0,
        "operand_values": {},
        "citations": [],
        "missing_operands": [],
        "ambiguous_operands": [],
    }


def validate_extraction(
    response: Any, *, operand_name: str, chunks: list[dict[str, Any]]
) -> dict[str, Any]:
    expected = {"status", "value", "value_text", "evidence_id", "quote", "reason"}
    if not isinstance(response, dict) or set(response) != expected:
        raise SolvingError("Operand extraction response has an invalid JSON schema.")
    status = response["status"]
    if status not in {"found", "missing", "ambiguous"}:
        raise SolvingError(f"Invalid operand extraction status: {status!r}.")
    if status != "found":
        if any(response[field] is not None for field in ("value", "value_text", "evidence_id", "quote")):
            raise SolvingError(f"{status} operand extraction must not contain a value or citation.")
        reason = response["reason"]
        if not isinstance(reason, str) or not reason.strip():
            raise SolvingError(f"{status} operand extraction must include a reason.")
        return {"status": status, "reason": reason.strip()}

    value = response["value"]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise SolvingError(f"Extracted value for {operand_name!r} must be a finite JSON number.")
    value_text = response["value_text"]
    if not isinstance(value_text, str) or not value_text.strip():
        raise SolvingError(f"Extracted value for {operand_name!r} must include its source number text.")
    evidence_id = response["evidence_id"]
    quote = response["quote"]
    if not isinstance(evidence_id, str) or not evidence_id:
        raise SolvingError(f"Extracted value for {operand_name!r} must cite an evidence_id.")
    if not isinstance(quote, str) or not quote.strip():
        raise SolvingError(f"Extracted value for {operand_name!r} must include an evidence quote.")
    selected_chunk = next((chunk for chunk in chunks if chunk.get("chunk_id") == evidence_id), None)
    if selected_chunk is None:
        raise SolvingError(f"Citation {evidence_id!r} is not part of operand {operand_name!r} evidence.")
    quote = quote.strip()
    if quote not in _citation_texts(selected_chunk):
        raise SolvingError(f"Citation quote for {operand_name!r} is not present in the cited evidence.")
    value_text = value_text.strip()
    if value_text not in quote:
        raise SolvingError(f"Source number text for {operand_name!r} is not present in its citation quote.")
    parsed_source_value = _parse_source_number(value_text)
    if parsed_source_value is None or not math.isclose(
        float(value), parsed_source_value, rel_tol=1e-12, abs_tol=1e-12
    ):
        raise SolvingError(f"Extracted number for {operand_name!r} does not match its cited source text.")
    return {
        "status": "found",
        "value": float(value),
        "value_text": value_text,
        "evidence_id": evidence_id,
        "quote": quote,
        "chunk": selected_chunk,
    }


def _parse_source_number(value_text: str) -> float | None:
    token = value_text.strip().replace(" ", "")
    negative_parentheses = token.startswith("(") and token.endswith(")")
    if negative_parentheses:
        token = token[1:-1]
    if not re.fullmatch(r"[+-]?\d[\d.,]*", token):
        return None
    sign = -1 if token.startswith("-") or negative_parentheses else 1
    token = token.lstrip("+-")
    if "," in token and "." in token:
        decimal_separator = "," if token.rfind(",") > token.rfind(".") else "."
        grouping_separator = "." if decimal_separator == "," else ","
        normalized = token.replace(grouping_separator, "").replace(decimal_separator, ".")
    elif "," in token:
        pieces = token.split(",")
        normalized = "".join(pieces) if len(pieces) > 2 or len(pieces[-1]) == 3 else ".".join(pieces)
    elif "." in token:
        pieces = token.split(".")
        normalized = (
            "".join(pieces)
            if len(pieces) > 2 or (len(pieces) == 2 and len(pieces[-1]) == 3 and len(pieces[0]) <= 3)
            else ".".join(pieces)
        )
    else:
        normalized = token
    try:
        number = sign * float(normalized)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _citation_texts(chunk: dict[str, Any]) -> list[str]:
    texts = [value for value in (chunk.get("text"),) if isinstance(value, str) and value]
    header = chunk.get("table_header")
    if isinstance(header, list) and all(isinstance(cell, str) for cell in header):
        texts.append(" | ".join(header))
    matched_rows = chunk.get("matched_table_rows")
    if isinstance(matched_rows, list):
        for row in matched_rows:
            if not isinstance(row, dict):
                continue
            label = row.get("label")
            cells = row.get("cells")
            columns = row.get("column_values")
            if isinstance(label, str) and isinstance(cells, list) and all(
                isinstance(cell, str) for cell in cells
            ):
                texts.append(" | ".join([label, *cells]))
            if isinstance(label, str) and isinstance(columns, list):
                details = [
                    f"{item['column']}: {item['value']}"
                    for item in columns
                    if isinstance(item, dict)
                    and isinstance(item.get("column"), str)
                    and isinstance(item.get("value"), str)
                ]
                if details:
                    texts.append(" | ".join([label, *details]))
    return texts
