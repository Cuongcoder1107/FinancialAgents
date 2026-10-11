"""Deterministic validation and normalisation rules for the Expansion agent."""

from __future__ import annotations

import logging
import re
from typing import Any, Callable

from langgraph_agents.expansion.schema import (
    ENTITY_SCOPE_REQUIRED_KEYS,
    QUERY_ENTITY_REQUIRED_KEYS,
    QUERY_KEY_REQUIRED_KEYS,
    QUERY_OPTIONAL_KEYS,
    QUERY_REQUIRED_KEYS,
    VALID_PERIODS,
    VALID_QUERY_INTENTS,
    VALID_REPORT_TYPES,
)
from langgraph_agents.shared.schema import normalize_report_type, normalize_reporting_period

LOGGER = logging.getLogger(__name__)

CompanyByCode = Callable[[str], dict[str, Any] | None]


class QueryExpansionError(RuntimeError):
    """Raised when the expansion agent cannot return valid metadata."""


def validate_optional_string(name: str, value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise QueryExpansionError(f"{name} must be a string or null.")
    return value.strip() or None


def validate_report_year(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not 1900 <= value <= 2100:
        raise QueryExpansionError(f"Invalid report_year: {value!r}")
    return value


def dedupe_strings(values: list[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for value in values:
        normalized = value.strip()
        if normalized and normalized.casefold() not in seen:
            seen.add(normalized.casefold())
            deduped.append(normalized)
    return deduped


def _validate_key(key: Any, index: int) -> dict[str, Any]:
    if not isinstance(key, dict):
        raise QueryExpansionError(f"entities[{index}].key must be an object.")
    missing = QUERY_KEY_REQUIRED_KEYS - set(key)
    unknown = set(key) - QUERY_KEY_REQUIRED_KEYS
    if missing or unknown:
        raise QueryExpansionError(f"Invalid key fields at entities[{index}]. Missing={missing}, unknown={unknown}")

    semantic_query = validate_optional_string(f"entities[{index}].key.semantic_query", key["semantic_query"])
    if not semantic_query:
        raise QueryExpansionError(f"entities[{index}].key.semantic_query must be non-empty.")
    keywords = key["keywords"]
    if not isinstance(keywords, list) or not keywords:
        raise QueryExpansionError(f"entities[{index}].key.keywords must be a non-empty list.")
    cleaned = []
    for keyword_index, keyword in enumerate(keywords):
        normalized = validate_optional_string(f"entities[{index}].key.keywords[{keyword_index}]", keyword)
        if not normalized:
            raise QueryExpansionError(f"entities[{index}].key.keywords[{keyword_index}] must be non-empty.")
        cleaned.append(normalized)
    return {"semantic_query": semantic_query, "keywords": dedupe_strings(cleaned)}


def _validate_scope_fields(entity: dict[str, Any], index: int) -> dict[str, Any]:
    company_code = validate_optional_string("company_code", entity["company_code"])
    company_name = validate_optional_string("company_name", entity["company_name"])
    if not company_code and not company_name:
        raise QueryExpansionError(f"entities[{index}] must identify a company by code or name.")
    reporting_period = normalize_reporting_period(
        validate_optional_string("reporting_period", entity["reporting_period"])
    )
    report_type = normalize_report_type(validate_optional_string("report_type", entity["report_type"]))
    if reporting_period is not None and reporting_period not in VALID_PERIODS:
        raise QueryExpansionError(f"Invalid reporting_period: {reporting_period!r}")
    if report_type is not None and report_type not in VALID_REPORT_TYPES:
        raise QueryExpansionError(f"Invalid report_type: {report_type!r}")
    return {
        "company_code": company_code.upper() if company_code else None,
        "company_name": company_name,
        "report_year": validate_report_year(entity["report_year"]),
        "reporting_period": reporting_period,
        "report_type": report_type,
    }


def validate_scope_entity(entity: Any, index: int) -> dict[str, Any]:
    if not isinstance(entity, dict):
        raise QueryExpansionError(f"entities[{index}] must be an object.")
    missing = ENTITY_SCOPE_REQUIRED_KEYS - set(entity)
    unknown = set(entity) - ENTITY_SCOPE_REQUIRED_KEYS
    if missing or unknown:
        raise QueryExpansionError(f"Invalid scope entity keys at index {index}. Missing={missing}, unknown={unknown}")
    return _validate_scope_fields(entity, index)


def validate_entity(entity: Any, index: int, intent: str) -> dict[str, Any]:
    if not isinstance(entity, dict):
        raise QueryExpansionError(f"entities[{index}] must be an object.")
    missing = QUERY_ENTITY_REQUIRED_KEYS - set(entity)
    unknown = set(entity) - QUERY_ENTITY_REQUIRED_KEYS
    if missing or unknown:
        raise QueryExpansionError(f"Invalid entity keys at index {index}. Missing={missing}, unknown={unknown}")

    validated = _validate_scope_fields(entity, index)
    need_calculate = entity["need_calculate"]
    if not isinstance(need_calculate, bool):
        raise QueryExpansionError(f"entities[{index}].need_calculate must be a boolean.")
    if intent == "search" and need_calculate:
        raise QueryExpansionError(f"entities[{index}].need_calculate must be false for intent=search.")
    return {**validated, "key": _validate_key(entity["key"], index), "need_calculate": need_calculate}


def _scope_signature(entity: dict[str, Any]) -> tuple[Any, ...]:
    return (
        entity["company_code"],
        entity["company_name"],
        entity["report_year"],
        entity["reporting_period"],
        entity["report_type"],
    )


def dedupe_scope_entities(entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for entity in entities:
        signature = _scope_signature(entity)
        if signature not in seen:
            seen.add(signature)
            deduped.append(entity)
    return deduped


def dedupe_entities(entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for entity in entities:
        signature = (
            *_scope_signature(entity),
            (entity["key"]["semantic_query"], tuple(entity["key"]["keywords"])),
            entity["need_calculate"],
        )
        if signature not in seen:
            seen.add(signature)
            deduped.append(entity)
    return deduped


def _extract_company_mentions(question: str) -> list[dict[str, str | None]]:
    mentions: list[dict[str, str | None]] = []
    for match in re.finditer(r"(?i)\bcông\s+ty\s+([A-Z0-9]{2,5})\b", question):
        token = match.group(1)
        if re.search(r"[A-Za-z]", token) and re.search(r"\d|[A-Za-z]{3,}", token):
            mentions.append({"company_code": token.upper(), "company_name": None})
        else:
            mentions.append({"company_code": None, "company_name": match.group(0).strip()})
    for match in re.finditer(r"(?<![A-Za-z0-9])([A-Z]{3}[0-9]?|[A-Z][0-9]{2})(?![A-Za-z0-9])", question):
        code = match.group(1).upper()
        if not any(mention["company_code"] == code for mention in mentions):
            mentions.append({"company_code": code, "company_name": None})
    return mentions


def _has_company(entity: Any) -> bool:
    return isinstance(entity, dict) and bool(entity.get("company_code") or entity.get("company_name"))


def repair_missing_company_entities(question: str | None, entities: list[Any]) -> list[Any]:
    """Fill entities the LLM left without a company using mentions found in the question."""

    mentions = _extract_company_mentions(question) if question else []
    if not mentions:
        return entities

    used: set[int] = set()
    for entity in entities:
        if not isinstance(entity, dict):
            continue
        code = validate_optional_string("company_code", entity.get("company_code"))
        name = validate_optional_string("company_name", entity.get("company_name"))
        for index, mention in enumerate(mentions):
            if index in used:
                continue
            if (code and mention["company_code"] and code.upper() == mention["company_code"]) or (
                name and mention["company_name"] and name.casefold() == mention["company_name"].casefold()
            ):
                used.add(index)
                break

    repaired = [dict(entity) if isinstance(entity, dict) else entity for entity in entities]
    for entity in repaired:
        if not isinstance(entity, dict) or _has_company(entity):
            continue
        index = next((i for i in range(len(mentions)) if i not in used), None)
        if index is None:
            continue
        used.add(index)
        entity["company_code"] = mentions[index]["company_code"]
        entity["company_name"] = mentions[index]["company_name"]
        LOGGER.info("[expansion] Repaired missing company entity from question: %s", mentions[index])
    return repaired


def validate_extraction_result(result: Any, question: str | None = None) -> dict[str, Any]:
    """Validate the entity-extraction reply: ``{entities, direct_response}``."""

    if not isinstance(result, dict):
        raise QueryExpansionError("Entity extraction response must be a JSON object.")
    required = {"entities", "direct_response"}
    if set(result) != required:
        raise QueryExpansionError(
            f"Invalid entity extraction keys. Missing={required - set(result)}, unknown={set(result) - required}"
        )
    entities = result["entities"]
    if not isinstance(entities, list):
        raise QueryExpansionError("entities must be a list.")

    direct_response = result["direct_response"]
    if direct_response is not None:
        direct_response = validate_optional_string("direct_response", direct_response)
        if not direct_response:
            raise QueryExpansionError("direct_response must be non-empty when present.")
        if entities:
            raise QueryExpansionError("entities must be empty when direct_response is present.")
        return {"intent": "other", "entities": [], "direct_response": direct_response}

    entities = repair_missing_company_entities(question, entities)
    return {
        "intent": "search",
        "entities": dedupe_scope_entities([validate_scope_entity(e, i) for i, e in enumerate(entities)]),
        "direct_response": None,
    }


def validate_result(result: Any, question: str | None = None) -> dict[str, Any]:
    """Validate the final Expansion output contract."""

    if not isinstance(result, dict):
        raise QueryExpansionError("Expansion response must be a JSON object.")
    missing = QUERY_REQUIRED_KEYS - set(result)
    unknown = set(result) - (QUERY_REQUIRED_KEYS | QUERY_OPTIONAL_KEYS)
    if missing or unknown:
        raise QueryExpansionError(f"Invalid metadata keys. Missing={missing}, unknown={unknown}")

    intent, entities = result["intent"], result["entities"]
    if intent not in VALID_QUERY_INTENTS:
        raise QueryExpansionError(f"Invalid intent: {intent!r}")
    if not isinstance(entities, list):
        raise QueryExpansionError("entities must be a list.")

    direct_response = result["direct_response"]
    if intent == "other":
        if entities:
            raise QueryExpansionError("entities must be empty for intent=other.")
        direct_response = validate_optional_string("direct_response", direct_response)
        if not direct_response:
            raise QueryExpansionError("direct_response must be non-empty for intent=other.")
    elif direct_response is not None:
        raise QueryExpansionError("direct_response must be null for search and calculate intents.")

    entities = repair_missing_company_entities(question, entities)
    validated = {
        "intent": intent,
        "entities": dedupe_entities([validate_entity(e, i, intent) for i, e in enumerate(entities)]),
        "direct_response": direct_response,
    }
    if "entity_plans" in result:
        if not isinstance(result["entity_plans"], list):
            raise QueryExpansionError("entity_plans must be a list when present.")
        validated["entity_plans"] = result["entity_plans"]
    return validated


def reject_inferred_entity_codes(question: str, entities: list[dict[str, Any]]) -> None:
    """Drop tickers the LLM inferred; keep only tickers literally present in the question."""

    for entity in entities:
        code = entity["company_code"]
        explicit = bool(code) and re.search(
            rf"(?<![A-Za-z0-9]){re.escape(code)}(?![A-Za-z0-9])", question, re.IGNORECASE
        )
        if code and not explicit:
            LOGGER.warning("[expansion] Rejecting inferred company_code=%s", code)
            entity["company_code"] = None
        entity["_company_code_explicit"] = bool(explicit)


def enrich_entity_from_code(entity: dict[str, Any], company_by_code: CompanyByCode | None) -> None:
    code = entity["company_code"]
    if not code or company_by_code is None:
        return
    candidate = company_by_code(code)
    if candidate and candidate.get("company_name"):
        entity["company_name"] = candidate["company_name"]


def retrieval_plan_from_formula(formula_plan: dict[str, Any]) -> dict[str, Any]:
    keywords: list[str] = []
    descriptions: list[str] = []
    for operand in formula_plan.get("operands") or []:
        if not isinstance(operand, dict):
            continue
        if isinstance(operand.get("description"), str):
            descriptions.append(operand["description"])
        terms = operand.get("search_terms")
        if isinstance(terms, list):
            keywords.extend(term for term in terms if isinstance(term, str))
    display = formula_plan.get("display_name") or formula_plan["metric"]
    return {
        "semantic_query": " và ".join(dedupe_strings(descriptions)) or display,
        "keywords": dedupe_strings(keywords) or [str(display)],
        "required_chunk_type": "table",
    }


def validate_entity_plan_response(plan: Any, *, entity_index: int) -> dict[str, Any]:
    required = {"intent", "metric_key", "search_focus", "keywords", "reason"}
    if not isinstance(plan, dict):
        raise QueryExpansionError("Entity planning response must be an object.")
    if set(plan) != required:
        raise QueryExpansionError(
            f"Invalid entity planning keys for entity {entity_index}. "
            f"Missing={required - set(plan)}, unknown={set(plan) - required}"
        )
    intent = plan["intent"]
    if intent not in VALID_QUERY_INTENTS:
        raise QueryExpansionError(f"Invalid entity intent: {intent!r}")
    metric_key = validate_optional_string("metric_key", plan["metric_key"])
    search_focus = validate_optional_string("search_focus", plan["search_focus"])
    reason = validate_optional_string("reason", plan["reason"])
    if not isinstance(plan["keywords"], list):
        raise QueryExpansionError("Entity planning keywords must be a list.")
    keywords = dedupe_strings([k for k in plan["keywords"] if isinstance(k, str)])

    if intent == "calculate" and not metric_key:
        raise QueryExpansionError("metric_key is required for calculate entity plans.")
    if intent != "calculate" and metric_key is not None:
        raise QueryExpansionError("metric_key must be null for non-calculate entity plans.")
    if intent in {"search", "calculate"} and not search_focus:
        raise QueryExpansionError("search_focus is required for search/calculate entity plans.")
    if intent in {"search", "calculate"} and not keywords:
        raise QueryExpansionError("keywords must be non-empty for search/calculate entity plans.")
    return {
        "intent": intent,
        "metric_key": metric_key,
        "search_focus": search_focus,
        "keywords": keywords,
        "reason": reason,
    }


def entity_from_plan(entity: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
    retrieval_plan = plan["retrieval_plan"]
    return {
        **entity,
        "key": {"semantic_query": retrieval_plan["semantic_query"], "keywords": retrieval_plan["keywords"]},
        "need_calculate": plan["intent"] == "calculate",
    }


def aggregate_intent(entity_plans: list[dict[str, Any]]) -> str:
    intents = {plan["intent"] for plan in entity_plans}
    if "calculate" in intents:
        return "calculate"
    return "search" if "search" in intents else "other"
