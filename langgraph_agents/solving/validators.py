"""Input and extraction validation for the Solving subgraph."""

from __future__ import annotations

import math
import re
import unicodedata
from decimal import Decimal, InvalidOperation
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
        "operand_units": {},
        "normalized_values": {},
        "citations": [],
        "missing_operands": [],
        "ambiguous_operands": [],
    }


def validate_extraction(
    response: Any, *, operand_name: str, chunks: list[dict[str, Any]]
) -> dict[str, Any]:
    expected = {"status", "value_text", "evidence_id", "table_unit", "reason"}
    if not isinstance(response, dict) or set(response) != expected:
        raise SolvingError("Operand extraction response has an invalid JSON schema.")
    status = response["status"]
    if status not in {"found", "missing", "ambiguous"}:
        raise SolvingError(f"Invalid operand extraction status: {status!r}.")
    if status != "found":
        if any(response[field] is not None for field in ("value_text", "evidence_id", "table_unit")):
            raise SolvingError(f"{status} operand extraction must not contain a value or citation.")
        reason = response["reason"]
        if not isinstance(reason, str) or not reason.strip():
            raise SolvingError(f"{status} operand extraction must include a reason.")
        return {"status": status, "reason": reason.strip()}

    value_text = response["value_text"]
    if not isinstance(value_text, str) or not value_text.strip():
        raise SolvingError(f"Extracted value for {operand_name!r} must be a normalized numeric string.")
    value_text = value_text.strip()
    if not re.fullmatch(r"-?(?:0|[1-9]\d*)(?:\.\d+)?", value_text):
        raise SolvingError(
            f"Extracted value for {operand_name!r} must use canonical numeric text without separators."
        )
    try:
        parsed_value = Decimal(value_text)
    except InvalidOperation as error:
        raise SolvingError(f"Invalid normalized number for {operand_name!r}.") from error
    if not parsed_value.is_finite():
        raise SolvingError(f"Extracted value for {operand_name!r} must be finite.")
    evidence_id = response["evidence_id"]
    if not isinstance(evidence_id, str) or not evidence_id:
        raise SolvingError(f"Extracted value for {operand_name!r} must cite an evidence_id.")
    selected_chunk = next((chunk for chunk in chunks if chunk.get("chunk_id") == evidence_id), None)
    if selected_chunk is None:
        raise SolvingError(f"Citation {evidence_id!r} is not part of operand {operand_name!r} evidence.")
    table_unit = response["table_unit"]
    source_unit = selected_chunk.get("table_unit")
    if not isinstance(table_unit, str) or not table_unit.strip():
        raise SolvingError(f"Extracted value for {operand_name!r} must include its table unit.")
    if not isinstance(source_unit, str) or _normalize_unit(table_unit) != _normalize_unit(source_unit):
        raise SolvingError(f"Extracted table unit for {operand_name!r} does not match its evidence.")
    return {
        "status": "found",
        "value_text": value_text,
        "evidence_id": evidence_id,
        "table_unit": table_unit.strip(),
        "chunk": selected_chunk,
    }


def _normalize_source_decimal(value_text: str, table_unit: str) -> tuple[Decimal, str]:
    try:
        value = Decimal(value_text)
    except InvalidOperation as error:
        raise SolvingError(f"Invalid normalized number: {value_text!r}.") from error
    if not value.is_finite():
        raise SolvingError(f"Normalized number must be finite: {value_text!r}.")
    currency, multiplier = _financial_unit_details(table_unit)
    return value * multiplier, currency


def unsupported_financial_units(units: dict[str, str]) -> dict[str, str]:
    """Return units that cannot be safely normalized to a base currency."""

    unsupported: dict[str, str] = {}
    for operand_name, unit in units.items():
        try:
            _financial_unit_details(unit)
        except SolvingError as error:
            if "Unsupported financial table unit" not in str(error):
                raise
            unsupported[operand_name] = str(error)
    return unsupported


def parse_normalized_number(value_text: str, table_unit: str) -> tuple[float, str]:
    """Parse source numeric text and convert its table scale to base currency."""

    normalized_decimal, currency = _normalize_source_decimal(value_text, table_unit)
    normalized_value = float(normalized_decimal)
    if not math.isfinite(normalized_value):
        raise SolvingError(f"Converted number is not finite: {value_text!r} {table_unit}.")
    return normalized_value, currency


def validate_normalized_inputs(
    response: Any,
    *,
    operand_values: dict[str, str],
    operand_units: dict[str, str],
    calculator_arguments: list[str],
) -> dict[str, Any]:
    """Validate the LLM's scale conversion against deterministic unit metadata."""

    expected_keys = {"status", "normalized_values", "normalized_units", "reason"}
    if not isinstance(response, dict) or set(response) != expected_keys:
        raise SolvingError("Input normalization response has an invalid JSON schema.")
    status = response["status"]
    reason = response["reason"]
    if not isinstance(reason, str) or not reason.strip():
        raise SolvingError("Input normalization response must include a reason.")
    if status == "ambiguous":
        if response["normalized_values"] is not None or response["normalized_units"] is not None:
            raise SolvingError("Ambiguous normalization must not contain normalized inputs.")
        return {"status": status, "reason": reason.strip()}
    if status != "ready":
        raise SolvingError(f"Invalid input normalization status: {status!r}.")

    normalized_values = response["normalized_values"]
    normalized_units = response["normalized_units"]
    if not isinstance(normalized_values, dict) or set(normalized_values) != set(calculator_arguments):
        raise SolvingError("Normalized values must match the calculator arguments exactly.")
    if not isinstance(normalized_units, dict) or set(normalized_units) != set(calculator_arguments):
        raise SolvingError("Normalized units must match the calculator arguments exactly.")

    validated_values: dict[str, float] = {}
    currencies: set[str] = set()
    for name in calculator_arguments:
        source_value = operand_values.get(name)
        source_unit = operand_units.get(name)
        output_value = normalized_values[name]
        output_unit = normalized_units[name]
        if source_value is None or source_unit is None:
            raise SolvingError(f"Missing extracted source value or unit for {name!r}.")
        if not isinstance(output_value, str) or not re.fullmatch(
            r"-?(?:0|[1-9]\d*)(?:\.\d+)?", output_value
        ):
            raise SolvingError(f"Normalized value for {name!r} must be canonical numeric text.")
        try:
            source_decimal = Decimal(source_value)
            output_decimal = Decimal(output_value)
        except InvalidOperation as error:
            raise SolvingError(f"Invalid normalized number for {name!r}.") from error
        if not source_decimal.is_finite() or not output_decimal.is_finite():
            raise SolvingError(f"Normalized number for {name!r} must be finite.")

        expected_decimal, source_currency = _normalize_source_decimal(source_value, source_unit)
        if output_unit != source_currency:
            raise SolvingError(
                f"Normalized unit for {name!r} must be base currency {source_currency!r}."
            )
        if output_decimal != expected_decimal:
            raise SolvingError(
                f"LLM normalization for {name!r} does not match the supported "
                f"{source_unit!r} to {source_currency!r} scale conversion."
            )
        normalized_number = float(output_decimal)
        if not math.isfinite(normalized_number):
            raise SolvingError(f"Converted number for {name!r} is not finite.")
        validated_values[name] = normalized_number
        currencies.add(source_currency)

    if len(currencies) != 1:
        raise SolvingError(
            f"Calculator inputs use incompatible currencies: {sorted(currencies)}. "
            "An explicit exchange-rate conversion is required."
        )
    return {
        "status": "ready",
        "normalized_values": validated_values,
        "normalized_units": normalized_units,
        "reason": reason.strip(),
    }


def _normalize_unit(unit: str) -> str:
    folded = unicodedata.normalize("NFD", unit.casefold())
    return "".join(char for char in folded if unicodedata.category(char) != "Mn").replace("đ", "d").strip()


def _financial_unit_details(unit: str) -> tuple[str, Decimal]:
    normalized = _normalize_unit(unit)
    aliases = {
        "vnd": ("VND", Decimal(1)),
        "dong": ("VND", Decimal(1)),
        "nghin vnd": ("VND", Decimal(1_000)),
        "nghin dong": ("VND", Decimal(1_000)),
        "trieu vnd": ("VND", Decimal(1_000_000)),
        "trieu dong": ("VND", Decimal(1_000_000)),
        "ty vnd": ("VND", Decimal(1_000_000_000)),
        "ty dong": ("VND", Decimal(1_000_000_000)),
        "usd": ("USD", Decimal(1)),
        "thousand usd": ("USD", Decimal(1_000)),
        "million usd": ("USD", Decimal(1_000_000)),
        "billion usd": ("USD", Decimal(1_000_000_000)),
    }
    try:
        return aliases[normalized]
    except KeyError as error:
        raise SolvingError(
            f"Unsupported financial table unit {unit!r}; cannot safely normalize calculator inputs."
        ) from error
