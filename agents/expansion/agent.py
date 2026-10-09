"""Expand a user's financial-report question into query metadata."""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, Callable


PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR))

from agents.expansion.schema import (
    ENTITY_SCOPE_REQUIRED_KEYS,
    QUERY_ENTITY_REQUIRED_KEYS,
    QUERY_KEY_REQUIRED_KEYS,
    QUERY_OPTIONAL_KEYS,
    QUERY_REQUIRED_KEYS,
    VALID_PERIODS,
    VALID_QUERY_INTENTS,
    VALID_REPORT_TYPES,
)
from agents.shared.schema import normalize_report_type, normalize_reporting_period
from skills.company_resolution_prompt import COMPANY_RESOLUTION_SYSTEM_PROMPT
from skills.expansion_entity_extraction_prompt import ENTITY_EXTRACTION_SYSTEM_PROMPT
from skills.expansion_entity_planning_prompt import ENTITY_PLANNING_SYSTEM_PROMPT
from skills.financial_chunk_policy import infer_required_chunk_type
from tools.company_lookup import search_company_by_stock_symbol, search_company_candidates
from tools.formula_plan_registry import (
    FormulaPlanError,
    get_formula_plan,
    list_supported_metrics,
)
from agents.shared.llm_client import LLMClientError, chat_json, load_dotenv


LOGGER = logging.getLogger(__name__)
REQUIRED_KEYS = QUERY_REQUIRED_KEYS
ENTITY_REQUIRED_KEYS = QUERY_ENTITY_REQUIRED_KEYS
VALID_INTENTS = VALID_QUERY_INTENTS


class QueryExpansionError(RuntimeError):
    """Raised when the expansion agent cannot return valid metadata."""


def _call_agent(question: str) -> dict[str, Any]:
    load_dotenv()
    LOGGER.info("[expansion] Calling entity extraction skill")
    try:
        result = chat_json(
            agent="expansion",
            messages=[
                {"role": "system", "content": ENTITY_EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
            max_tokens=500,
            title="Financial report entity extraction",
        )
    except LLMClientError as error:
        raise QueryExpansionError(str(error)) from error

    LOGGER.info("[expansion] Entity extraction response received")
    LOGGER.debug("[expansion] Extracted entities: %s", result)
    return result


def _call_entity_planning_agent(question: str, entity: dict[str, Any]) -> dict[str, Any]:
    load_dotenv()
    user_prompt = json.dumps(
        {
            "question": question,
            "entity": entity,
            "supported_metrics": list_supported_metrics(),
        },
        ensure_ascii=False,
        indent=2,
    )
    LOGGER.info("[expansion] Calling entity planning skill")
    try:
        result = chat_json(
            agent="expansion",
            messages=[
                {"role": "system", "content": ENTITY_PLANNING_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=350,
            title="Financial report entity planning",
        )
    except LLMClientError as error:
        raise QueryExpansionError(str(error)) from error

    LOGGER.debug("[expansion] Entity plan response: %s", result)
    return result


def _validate_optional_string(name: str, value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise QueryExpansionError(f"{name} must be a string or null.")
    value = value.strip()
    return value or None


def _validate_report_year(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not 1900 <= value <= 2100:
        raise QueryExpansionError(f"Invalid report_year: {value!r}")
    return value


def _validate_key(key: Any, index: int) -> dict[str, Any]:
    if not isinstance(key, dict):
        raise QueryExpansionError(f"entities[{index}].key must be an object.")
    missing = QUERY_KEY_REQUIRED_KEYS - set(key)
    unknown = set(key) - QUERY_KEY_REQUIRED_KEYS
    if missing or unknown:
        raise QueryExpansionError(
            f"Invalid key fields at entities[{index}]. Missing={missing}, unknown={unknown}"
        )

    semantic_query = _validate_optional_string(
        f"entities[{index}].key.semantic_query", key["semantic_query"]
    )
    if not semantic_query:
        raise QueryExpansionError(f"entities[{index}].key.semantic_query must be non-empty.")

    keywords = key["keywords"]
    if not isinstance(keywords, list) or not keywords:
        raise QueryExpansionError(f"entities[{index}].key.keywords must be a non-empty list.")
    normalized_keywords = []
    seen_keywords = set()
    for keyword_index, keyword in enumerate(keywords):
        normalized = _validate_optional_string(
            f"entities[{index}].key.keywords[{keyword_index}]", keyword
        )
        if not normalized:
            raise QueryExpansionError(
                f"entities[{index}].key.keywords[{keyword_index}] must be non-empty."
            )
        dedupe_key = normalized.casefold()
        if dedupe_key not in seen_keywords:
            seen_keywords.add(dedupe_key)
            normalized_keywords.append(normalized)

    return {"semantic_query": semantic_query, "keywords": normalized_keywords}


def _validate_scope_entity(entity: Any, index: int) -> dict[str, Any]:
    if not isinstance(entity, dict):
        raise QueryExpansionError(f"entities[{index}] must be an object.")

    missing = ENTITY_SCOPE_REQUIRED_KEYS - set(entity)
    unknown = set(entity) - ENTITY_SCOPE_REQUIRED_KEYS
    if missing or unknown:
        raise QueryExpansionError(
            f"Invalid scope entity keys at index {index}. Missing={missing}, unknown={unknown}"
        )

    company_code = _validate_optional_string("company_code", entity["company_code"])
    company_name = _validate_optional_string("company_name", entity["company_name"])
    if not company_code and not company_name:
        raise QueryExpansionError(
            f"entities[{index}] must identify a company by code or name."
        )

    report_year = _validate_report_year(entity["report_year"])
    reporting_period = normalize_reporting_period(
        _validate_optional_string("reporting_period", entity["reporting_period"])
    )
    report_type = normalize_report_type(_validate_optional_string("report_type", entity["report_type"]))
    if reporting_period is not None and reporting_period not in VALID_PERIODS:
        raise QueryExpansionError(f"Invalid reporting_period: {reporting_period!r}")
    if report_type is not None and report_type not in VALID_REPORT_TYPES:
        raise QueryExpansionError(f"Invalid report_type: {report_type!r}")

    return {
        "company_code": company_code.upper() if company_code else None,
        "company_name": company_name,
        "report_year": report_year,
        "reporting_period": reporting_period,
        "report_type": report_type,
    }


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


def _entity_has_company(entity: Any) -> bool:
    return isinstance(entity, dict) and bool(entity.get("company_code") or entity.get("company_name"))


def _repair_missing_company_entities(
    question: str | None,
    entities: list[Any],
) -> list[Any]:
    if not question:
        return entities

    mentions = _extract_company_mentions(question)
    if not mentions:
        return entities

    used_indexes: set[int] = set()
    for entity in entities:
        if not isinstance(entity, dict):
            continue
        company_code = _validate_optional_string("company_code", entity.get("company_code"))
        company_name = _validate_optional_string("company_name", entity.get("company_name"))
        for index, mention in enumerate(mentions):
            if index in used_indexes:
                continue
            if company_code and mention["company_code"] and company_code.upper() == mention["company_code"]:
                used_indexes.add(index)
                break
            if company_name and mention["company_name"] and company_name.casefold() == mention["company_name"].casefold():
                used_indexes.add(index)
                break

    repaired = [dict(entity) if isinstance(entity, dict) else entity for entity in entities]
    for entity in repaired:
        if not isinstance(entity, dict) or _entity_has_company(entity):
            continue
        replacement = next(
            (mention for index, mention in enumerate(mentions) if index not in used_indexes),
            None,
        )
        if replacement is None:
            continue
        used_indexes.add(mentions.index(replacement))
        entity["company_code"] = replacement["company_code"]
        entity["company_name"] = replacement["company_name"]
        LOGGER.info("[expansion] Repaired missing company entity from user question: %s", replacement)

    return repaired


def _validate_entity(entity: Any, index: int, intent: str) -> dict[str, Any]:
    if not isinstance(entity, dict):
        raise QueryExpansionError(f"entities[{index}] must be an object.")

    missing = ENTITY_REQUIRED_KEYS - set(entity)
    unknown = set(entity) - ENTITY_REQUIRED_KEYS
    if missing or unknown:
        raise QueryExpansionError(
            f"Invalid entity keys at index {index}. Missing={missing}, unknown={unknown}"
        )

    company_code = _validate_optional_string("company_code", entity["company_code"])
    company_name = _validate_optional_string("company_name", entity["company_name"])
    if not company_code and not company_name:
        raise QueryExpansionError(
            f"entities[{index}] must identify a company by code or name."
        )
    report_year = _validate_report_year(entity["report_year"])
    reporting_period = normalize_reporting_period(_validate_optional_string("reporting_period", entity["reporting_period"]))
    report_type = normalize_report_type(_validate_optional_string("report_type", entity["report_type"]))
    key = _validate_key(entity["key"], index)
    need_calculate = entity["need_calculate"]

    if not isinstance(need_calculate, bool):
        raise QueryExpansionError(f"entities[{index}].need_calculate must be a boolean.")
    if intent == "search" and need_calculate:
        raise QueryExpansionError(f"entities[{index}].need_calculate must be false for intent=search.")

    if reporting_period is not None and reporting_period not in VALID_PERIODS:
        raise QueryExpansionError(f"Invalid reporting_period: {reporting_period!r}")
    if report_type is not None and report_type not in VALID_REPORT_TYPES:
        raise QueryExpansionError(f"Invalid report_type: {report_type!r}")

    return {
        "company_code": company_code.upper() if company_code else None,
        "company_name": company_name,
        "report_year": report_year,
        "reporting_period": reporting_period,
        "report_type": report_type,
        "key": key,
        "need_calculate": need_calculate,
    }


def _dedupe_entities(entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for entity in entities:
        key = (
            entity["company_code"],
            entity["company_name"],
            entity["report_year"],
            entity["reporting_period"],
            entity["report_type"],
            (
                entity["key"]["semantic_query"],
                tuple(entity["key"]["keywords"]),
            ) if entity["key"] else None,
            entity["need_calculate"],
        )
        if key not in seen:
            seen.add(key)
            deduped.append(entity)
    return deduped


def _dedupe_scope_entities(entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for entity in entities:
        key = (
            entity["company_code"],
            entity["company_name"],
            entity["report_year"],
            entity["reporting_period"],
            entity["report_type"],
        )
        if key not in seen:
            seen.add(key)
            deduped.append(entity)
    return deduped


def _validate_extraction_result(result: dict[str, Any], question: str | None = None) -> dict[str, Any]:
    if not isinstance(result, dict):
        raise QueryExpansionError("Entity extraction response must be a JSON object.")

    # Backward compatibility: older tests and callers may still mock the former
    # full expansion schema with intent/key/need_calculate fields.
    if QUERY_REQUIRED_KEYS <= set(result):
        return _validate_result(result, question=question)

    required = {"entities", "direct_response"}
    missing = required - set(result)
    unknown = set(result) - required
    if missing or unknown:
        raise QueryExpansionError(f"Invalid entity extraction keys. Missing={missing}, unknown={unknown}")

    entities = result["entities"]
    if not isinstance(entities, list):
        raise QueryExpansionError("entities must be a list.")

    direct_response = result["direct_response"]
    if direct_response is not None:
        direct_response = _validate_optional_string("direct_response", direct_response)
        if not direct_response:
            raise QueryExpansionError("direct_response must be non-empty when present.")
        if entities:
            raise QueryExpansionError("entities must be empty when direct_response is present.")
        return {"intent": "other", "entities": [], "direct_response": direct_response}

    entities = _repair_missing_company_entities(question, entities)
    return {
        "intent": "search",
        "entities": _dedupe_scope_entities(
            [_validate_scope_entity(entity, index) for index, entity in enumerate(entities)]
        ),
        "direct_response": None,
    }


def _validate_result(result: dict[str, Any], question: str | None = None) -> dict[str, Any]:
    if not isinstance(result, dict):
        raise QueryExpansionError("Expansion response must be a JSON object.")

    allowed = REQUIRED_KEYS | QUERY_OPTIONAL_KEYS
    missing = REQUIRED_KEYS - set(result)
    unknown = set(result) - allowed
    if missing or unknown:
        raise QueryExpansionError(f"Invalid metadata keys. Missing={missing}, unknown={unknown}")

    intent = result["intent"]
    entities = result["entities"]

    if intent not in VALID_INTENTS:
        raise QueryExpansionError(f"Invalid intent: {intent!r}")
    if not isinstance(entities, list):
        raise QueryExpansionError("entities must be a list.")

    direct_response = result["direct_response"]
    if intent == "other":
        if entities:
            raise QueryExpansionError("entities must be empty for intent=other.")
        direct_response = _validate_optional_string("direct_response", direct_response)
        if not direct_response:
            raise QueryExpansionError("direct_response must be non-empty for intent=other.")
    elif direct_response is not None:
        raise QueryExpansionError("direct_response must be null for search and calculate intents.")

    entities = _repair_missing_company_entities(question, entities)

    validated = {
        "intent": intent,
        "entities": _dedupe_entities(
            [_validate_entity(entity, index, intent) for index, entity in enumerate(entities)]
        ),
        "direct_response": direct_response,
    }
    if "entity_plans" in result:
        if not isinstance(result["entity_plans"], list):
            raise QueryExpansionError("entity_plans must be a list when present.")
        validated["entity_plans"] = result["entity_plans"]
    return validated


def _has_explicit_company_code(question: str, company_code: str | None) -> bool:
    """Accept a ticker directly only when it is explicitly present in the question."""

    if not company_code:
        return False
    return (
        re.search(
            rf"(?<![A-Za-z0-9]){re.escape(company_code)}(?![A-Za-z0-9])",
            question,
            re.IGNORECASE,
        )
        is not None
    )


def _reject_inferred_entity_codes(question: str, entities: list[dict[str, Any]]) -> None:
    for entity in entities:
        company_code = entity["company_code"]
        if company_code and not _has_explicit_company_code(question, company_code):
            LOGGER.warning(
                "[expansion] Rejecting inferred company_code=%s; ticker was not explicit in user question",
                company_code,
            )
            entity["company_code"] = None
            entity["_company_code_explicit"] = False
        else:
            entity["_company_code_explicit"] = bool(company_code)


def _resolve_company(
    question: str,
    initial_company_name: str,
    candidates: list[dict[str, Any]],
) -> dict[str, str | None]:
    """Ask the agent to select a company from Neo4j candidates."""

    LOGGER.info("[expansion] Resolving company against %d candidate(s)", len(candidates))
    user_prompt = json.dumps(
        {
            "user_question": question,
            "initial_company_name": initial_company_name,
            "candidates": candidates,
        },
        ensure_ascii=False,
        indent=2,
    )
    try:
        result = chat_json(
            agent="expansion",
            messages=[
                {"role": "system", "content": COMPANY_RESOLUTION_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=120,
            title="Financial report company resolution",
        )
    except LLMClientError as error:
        raise QueryExpansionError(str(error)) from error

    if not isinstance(result, dict) or set(result) != {"company_code", "company_name"}:
        raise QueryExpansionError("Company resolution response has an invalid schema.")
    if result["company_code"] is not None and not isinstance(result["company_code"], str):
        raise QueryExpansionError("Resolved company_code must be a string or null.")
    if result["company_name"] is not None and not isinstance(result["company_name"], str):
        raise QueryExpansionError("Resolved company_name must be a string or null.")

    selected = {
        "company_code": result["company_code"].upper() if result["company_code"] else None,
        "company_name": result["company_name"],
    }
    LOGGER.info("[expansion] Company resolution result: %s", selected)
    return selected


CompanyByCode = Callable[[str], dict[str, Any] | None]
CompanyCandidates = Callable[[str], list[dict[str, Any]]]
DEFAULT_COMPANY_TOOL = object()


def _enrich_entity_from_code(
    entity: dict[str, Any],
    company_by_code: CompanyByCode | None,
) -> None:
    """Add company name for an explicit ticker entity using caller-supplied data."""

    company_code = entity["company_code"]
    if not company_code or company_by_code is None:
        return
    try:
        candidate = company_by_code(company_code)
    except Exception as error:
        LOGGER.error("[expansion] Stock-symbol company lookup failed: %s", error)
        raise QueryExpansionError(str(error)) from error
    if candidate and candidate.get("company_name"):
        entity["company_name"] = candidate["company_name"]


def _resolve_entity_from_name(
    question: str,
    entity: dict[str, Any],
    company_candidates: CompanyCandidates | None,
) -> None:
    if entity.get("_company_code_explicit"):
        return

    company_name = entity["company_name"]
    if not company_name or company_candidates is None:
        return

    LOGGER.info("[expansion] Resolving company name from supplied candidates: %s", company_name)
    try:
        candidates = company_candidates(company_name)
    except Exception as error:
        LOGGER.error("[expansion] Company candidate provider failed: %s", error)
        raise QueryExpansionError(str(error)) from error

    if not candidates:
        LOGGER.info("[expansion] No company candidates found for %s", company_name)
        return

    resolved = _resolve_company(question, company_name, candidates)
    if resolved["company_code"]:
        entity["company_code"] = resolved["company_code"]
    if resolved["company_name"]:
        entity["company_name"] = resolved["company_name"]


def _enrich_entities(
    question: str,
    entities: list[dict[str, Any]],
    *,
    company_by_code: CompanyByCode | None = None,
    company_candidates: CompanyCandidates | None = None,
) -> list[dict[str, Any]]:
    enriched = [dict(entity) for entity in entities]
    _reject_inferred_entity_codes(question, enriched)

    for entity in enriched:
        _enrich_entity_from_code(entity, company_by_code)

    for entity in enriched:
        _resolve_entity_from_name(question, entity, company_candidates)

    for entity in enriched:
        entity.pop("_company_code_explicit", None)

    return _dedupe_entities(enriched)


def _enrich_scope_entities(
    question: str,
    entities: list[dict[str, Any]],
    *,
    company_by_code: CompanyByCode | None = None,
    company_candidates: CompanyCandidates | None = None,
) -> list[dict[str, Any]]:
    enriched = [dict(entity) for entity in entities]
    _reject_inferred_entity_codes(question, enriched)

    for entity in enriched:
        _enrich_entity_from_code(entity, company_by_code)

    for entity in enriched:
        _resolve_entity_from_name(question, entity, company_candidates)

    for entity in enriched:
        entity.pop("_company_code_explicit", None)

    return _dedupe_scope_entities(enriched)


def _dedupe_strings(values: list[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for value in values:
        normalized = value.strip()
        if not normalized:
            continue
        key = normalized.casefold()
        if key not in seen:
            seen.add(key)
            deduped.append(normalized)
    return deduped


def _retrieval_plan_from_formula(formula_plan: dict[str, Any]) -> dict[str, Any]:
    keywords: list[str] = []
    descriptions: list[str] = []
    for operand in formula_plan.get("operands") or []:
        if isinstance(operand, dict):
            description = operand.get("description")
            if isinstance(description, str):
                descriptions.append(description)
            search_terms = operand.get("search_terms")
            if isinstance(search_terms, list):
                keywords.extend(term for term in search_terms if isinstance(term, str))
    keywords = _dedupe_strings(keywords)
    semantic_query = " và ".join(_dedupe_strings(descriptions)) or formula_plan.get("display_name") or formula_plan["metric"]
    return {
        "semantic_query": semantic_query,
        "keywords": keywords or [str(formula_plan.get("display_name") or formula_plan["metric"])],
        "required_chunk_type": "table",
    }


def _validate_entity_plan_response(plan: Any, *, entity_index: int) -> dict[str, Any]:
    if not isinstance(plan, dict):
        raise QueryExpansionError("Entity planning response must be an object.")
    required = {"intent", "metric_key", "search_focus", "keywords", "reason"}
    missing = required - set(plan)
    unknown = set(plan) - required
    if missing or unknown:
        raise QueryExpansionError(
            f"Invalid entity planning keys for entity {entity_index}. Missing={missing}, unknown={unknown}"
        )

    intent = plan["intent"]
    if intent not in VALID_INTENTS:
        raise QueryExpansionError(f"Invalid entity intent: {intent!r}")
    metric_key = _validate_optional_string("metric_key", plan["metric_key"])
    search_focus = _validate_optional_string("search_focus", plan["search_focus"])
    reason = _validate_optional_string("reason", plan["reason"])
    keywords = plan["keywords"]
    if not isinstance(keywords, list):
        raise QueryExpansionError("Entity planning keywords must be a list.")
    clean_keywords = _dedupe_strings([keyword for keyword in keywords if isinstance(keyword, str)])

    if intent == "calculate" and not metric_key:
        raise QueryExpansionError("metric_key is required for calculate entity plans.")
    if intent != "calculate" and metric_key is not None:
        raise QueryExpansionError("metric_key must be null for non-calculate entity plans.")
    if intent in {"search", "calculate"} and not search_focus:
        raise QueryExpansionError("search_focus is required for search/calculate entity plans.")
    if intent in {"search", "calculate"} and not clean_keywords:
        raise QueryExpansionError("keywords must be non-empty for search/calculate entity plans.")

    return {
        "intent": intent,
        "metric_key": metric_key,
        "search_focus": search_focus,
        "keywords": clean_keywords,
        "reason": reason,
    }


def _plan_entity(question: str, entity: dict[str, Any], entity_index: int) -> dict[str, Any]:
    raw_plan = _validate_entity_plan_response(
        _call_entity_planning_agent(question, entity),
        entity_index=entity_index,
    )
    formula_plan = None
    if raw_plan["intent"] == "calculate":
        try:
            formula_plan = get_formula_plan(raw_plan["metric_key"] or "")
        except FormulaPlanError as error:
            raise QueryExpansionError(str(error)) from error
        retrieval_plan = _retrieval_plan_from_formula(formula_plan)
        # Keep the planner's focus as additional natural language context without
        # allowing it to override deterministic operand terms.
        if raw_plan["search_focus"]:
            retrieval_plan["semantic_query"] = raw_plan["search_focus"]
    elif raw_plan["intent"] == "search":
        required_chunk_type = infer_required_chunk_type(
            intent="search",
            semantic_query=raw_plan["search_focus"],
            keywords=raw_plan["keywords"],
        )
        retrieval_plan = {
            "semantic_query": raw_plan["search_focus"],
            "keywords": raw_plan["keywords"],
            "required_chunk_type": required_chunk_type,
        }
    else:
        retrieval_plan = {
            "semantic_query": "",
            "keywords": [],
            "required_chunk_type": None,
        }

    return {
        "entity_index": entity_index,
        "intent": raw_plan["intent"],
        "metric_key": raw_plan["metric_key"],
        "formula_plan": formula_plan,
        "retrieval_plan": retrieval_plan,
        "reason": raw_plan["reason"],
    }


def _entity_from_plan(entity: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
    retrieval_plan = plan["retrieval_plan"]
    return {
        **entity,
        "key": {
            "semantic_query": retrieval_plan["semantic_query"],
            "keywords": retrieval_plan["keywords"],
        },
        "need_calculate": plan["intent"] == "calculate",
    }


def _aggregate_intent(entity_plans: list[dict[str, Any]]) -> str:
    intents = {plan["intent"] for plan in entity_plans}
    if "calculate" in intents:
        return "calculate"
    if "search" in intents:
        return "search"
    return "other"


def _build_planned_result(question: str, scoped: dict[str, Any]) -> dict[str, Any]:
    if scoped["intent"] == "other":
        return {"intent": "other", "entities": [], "direct_response": scoped["direct_response"], "entity_plans": []}

    entity_plans = [
        _plan_entity(question, entity, index)
        for index, entity in enumerate(scoped["entities"])
    ]
    entities = [
        _entity_from_plan(entity, plan)
        for entity, plan in zip(scoped["entities"], entity_plans, strict=True)
        if plan["intent"] in {"search", "calculate"}
    ]
    intent = _aggregate_intent(entity_plans)
    if intent == "other":
        return {
            "intent": "other",
            "entities": [],
            "direct_response": "Tôi chưa xác định được yêu cầu báo cáo tài chính phù hợp.",
            "entity_plans": entity_plans,
        }
    return {
        "intent": intent,
        "entities": entities,
        "direct_response": None,
        "entity_plans": entity_plans,
    }


def expand_query(
    question: str,
    *,
    company_by_code: CompanyByCode | None | object = DEFAULT_COMPANY_TOOL,
    company_candidates: CompanyCandidates | None | object = DEFAULT_COMPANY_TOOL,
) -> dict[str, Any]:
    """Expand one user question into validated query metadata.

    Company lookup tools are owned by the expansion agent. Callers can override
    or disable them in tests by passing provider callables or ``None``.
    """

    if not question or not question.strip():
        raise QueryExpansionError("The user question cannot be empty.")
    question = question.strip()
    if company_by_code is DEFAULT_COMPANY_TOOL:
        company_by_code = search_company_by_stock_symbol
    if company_candidates is DEFAULT_COMPANY_TOOL:
        company_candidates = search_company_candidates
    LOGGER.info("[expansion] Received question: %s", question)
    initial = _validate_extraction_result(_call_agent(question), question=question)
    LOGGER.info("[expansion] Initial entity extraction: %s", initial)

    if initial["intent"] == "other":
        final = _validate_result(
            {"intent": "other", "entities": [], "direct_response": initial["direct_response"], "entity_plans": []},
            question=question,
        )
        LOGGER.info("[expansion] Final metadata: %s", final)
        return final

    has_legacy_entities = all(
        isinstance(entity, dict) and {"key", "need_calculate"} <= set(entity)
        for entity in initial["entities"]
    )
    if has_legacy_entities:
        final_metadata = dict(initial)
        final_metadata["entities"] = _enrich_entities(
            question,
            initial["entities"],
            company_by_code=company_by_code,
            company_candidates=company_candidates,
        )
    else:
        scoped = dict(initial)
        scoped["entities"] = _enrich_scope_entities(
            question,
            initial["entities"],
            company_by_code=company_by_code,
            company_candidates=company_candidates,
        )
        final_metadata = _build_planned_result(question, scoped)

    final = _validate_result(final_metadata, question=question)
    LOGGER.info("[expansion] Final metadata: %s", final)
    return final


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="*", help="User question in Vietnamese")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    question = " ".join(args.question).strip() or input("CÃ¢u há»i: ").strip()

    try:
        print(json.dumps(expand_query(question), ensure_ascii=False, indent=2))
        return 0
    except QueryExpansionError as error:
        print(f"Expansion failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

