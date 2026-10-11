"""Pure input validation and retrieval-task building for the Retrieval agent."""

from __future__ import annotations

from typing import Any

from langgraph_agents.retrieval.errors import RetrievalError
from langgraph_agents.shared.schema import (
    VALID_PERIODS,
    VALID_REPORT_TYPES,
    normalize_report_type,
    normalize_reporting_period,
)

VALID_CHUNK_TYPES = {"text", "table"}


def _validate_entity(entity: Any) -> dict[str, Any]:
    if not isinstance(entity, dict):
        raise RetrievalError("entity must be an object.")
    entity = dict(entity)
    code, name = entity.get("company_code"), entity.get("company_name")
    if not code and not name:
        raise RetrievalError("entity must identify a company (company_code or company_name).")
    for field, value in (("company_code", code), ("company_name", name)):
        if value is not None and not isinstance(value, str):
            raise RetrievalError(f"entity.{field} must be a string or null.")

    year = entity.get("report_year")
    if year is not None and (isinstance(year, bool) or not isinstance(year, int) or not 1900 <= year <= 2100):
        raise RetrievalError(f"Invalid entity.report_year: {year!r}")

    period = normalize_reporting_period(entity.get("reporting_period"))
    report_type = normalize_report_type(entity.get("report_type"))
    if period is not None and period not in VALID_PERIODS:
        raise RetrievalError(f"Invalid entity.reporting_period: {period!r}")
    if report_type is not None and report_type not in VALID_REPORT_TYPES:
        raise RetrievalError(f"Invalid entity.report_type: {report_type!r}")

    return {
        "company_code": code or None,
        "company_name": name or None,
        "report_year": year,
        "reporting_period": period,
        "report_type": report_type,
        **{key: entity[key] for key in ("key", "need_calculate") if key in entity},
    }


def validate_input(state: Any) -> dict[str, Any]:
    """Validate and normalise ``{question, entity_index, entity, entity_plan}``."""

    if not isinstance(state, dict):
        raise RetrievalError("Retrieval input must be an object.")
    question = state.get("question")
    entity_index = state.get("entity_index")
    entity_plan = state.get("entity_plan")
    if not isinstance(question, str) or not question.strip():
        raise RetrievalError("question must be a non-empty string.")
    if isinstance(entity_index, bool) or not isinstance(entity_index, int) or entity_index < 0:
        raise RetrievalError("entity_index must be a non-negative integer.")
    if not isinstance(entity_plan, dict):
        raise RetrievalError("entity_plan must be an object.")
    if entity_plan.get("intent") not in {"search", "calculate"}:
        raise RetrievalError(f"Invalid entity_plan.intent: {entity_plan.get('intent')!r}")
    if not isinstance(entity_plan.get("retrieval_plan"), dict):
        raise RetrievalError("entity_plan.retrieval_plan must be an object.")
    formula_plan = entity_plan.get("formula_plan")
    if formula_plan is not None and not isinstance(formula_plan, dict):
        raise RetrievalError("entity_plan.formula_plan must be an object when present.")

    return {
        "question": question.strip(),
        "entity_index": entity_index,
        "entity": _validate_entity(state.get("entity")),
        "entity_plan": entity_plan,
    }


def clean_keywords(values: Any) -> list[str]:
    if not isinstance(values, list):
        return []
    keywords: list[str] = []
    seen: set[str] = set()
    for value in values:
        if isinstance(value, str) and value.strip() and value.strip().casefold() not in seen:
            seen.add(value.strip().casefold())
            keywords.append(value.strip())
    return keywords


def build_tasks(*, question: str, entity: dict[str, Any], entity_plan: dict[str, Any]) -> list[dict[str, Any]]:
    """One task per formula operand for ``calculate``; a single query task otherwise."""

    retrieval_plan = entity_plan["retrieval_plan"]
    key = entity.get("key") or {}
    chunk_type = retrieval_plan.get("required_chunk_type")
    chunk_type = chunk_type if chunk_type in VALID_CHUNK_TYPES else None
    plan_keywords = clean_keywords(retrieval_plan.get("keywords")) or clean_keywords(key.get("keywords"))
    plan_query = retrieval_plan.get("semantic_query") or key.get("semantic_query") or question

    tasks: list[dict[str, Any]] = []
    if entity_plan["intent"] == "calculate":
        operands = (entity_plan.get("formula_plan") or {}).get("operands") or []
        for operand in operands:
            if not isinstance(operand, dict):
                continue
            name = operand.get("name")
            if not isinstance(name, str) or not name.strip():
                continue
            description = operand.get("description")
            parts = [
                description.strip() if isinstance(description, str) and description.strip() else None,
                entity.get("company_code") or entity.get("company_name"),
                str(entity["report_year"]) if entity.get("report_year") is not None else None,
            ]
            tasks.append(
                {
                    "task_id": f"operand:{name.strip()}",
                    "purpose": "operand",
                    "operand_name": name.strip(),
                    "semantic_query": " ".join(part for part in parts if part) or plan_query,
                    "keywords": clean_keywords(operand.get("search_terms")) or plan_keywords,
                    "required_chunk_type": chunk_type or "table",
                }
            )
        if tasks:
            return tasks

    return [
        {
            "task_id": "query",
            "purpose": "query",
            "operand_name": None,
            "semantic_query": plan_query,
            "keywords": plan_keywords,
            "required_chunk_type": chunk_type,
        }
    ]
