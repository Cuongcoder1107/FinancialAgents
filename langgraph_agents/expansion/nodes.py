"""Node functions for the Expansion subgraph.

Deterministic validation and planning rules are reused from the legacy agent so
both implementations stay behaviourally identical until the legacy one is removed.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langgraph.types import Send

from langgraph_agents.expansion import validators as rules
from langgraph_agents.expansion.chunk_policy import infer_required_chunk_type
from langgraph_agents.expansion.skills.company_resolution import COMPANY_RESOLUTION_SYSTEM_PROMPT
from langgraph_agents.expansion.skills.entity_extraction import ENTITY_EXTRACTION_SYSTEM_PROMPT
from langgraph_agents.expansion.skills.entity_planning import ENTITY_PLANNING_SYSTEM_PROMPT
from langgraph_agents.expansion.state import ExpansionState, PlanEntityInput
from langgraph_agents.expansion.validators import QueryExpansionError

LOGGER = logging.getLogger(__name__)

NO_INTENT_RESPONSE = "Tôi chưa xác định được yêu cầu báo cáo tài chính phù hợp."


@dataclass(frozen=True)
class ExpansionDeps:
    llm: BaseChatModel
    lookup_by_symbol: Runnable
    search_candidates: Runnable
    get_formula_plan: Runnable
    list_metrics: Runnable
    max_retries: int = 2


def invoke_json(llm: BaseChatModel, system_prompt: str, user_content: str) -> Any:
    """Call the chat model and parse its JSON reply."""

    try:
        message = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_content)])
    except Exception as error:
        raise QueryExpansionError(f"LLM call failed: {error}") from error

    content = message.content if isinstance(message.content, str) else json.dumps(message.content)
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
    try:
        return json.loads(content)
    except json.JSONDecodeError as error:
        raise QueryExpansionError(f"LLM returned invalid JSON: {error}") from error


def _feedback(state: ExpansionState) -> dict[str, Any] | None:
    findings = state.get("review_findings") or []
    missing = state.get("missing_fields") or []
    if not findings and not missing:
        return None
    return {"review_findings": findings, "missing_fields": missing}


def _run_tool(tool: Runnable, payload: Any) -> Any:
    try:
        return tool.invoke(payload)
    except Exception as error:
        LOGGER.error("[expansion] Tool %s failed: %s", getattr(tool, "name", tool), error)
        raise QueryExpansionError(str(error)) from error


def extract_entities(state: ExpansionState, deps: ExpansionDeps) -> dict[str, Any]:
    question = state["question"]
    attempts = state.get("attempts", 0)
    payload: Any = question
    feedback = _feedback(state)
    if feedback or state.get("error"):
        payload = json.dumps(
            {"question": question, "review_feedback": feedback, "previous_error": state.get("error")},
            ensure_ascii=False,
        )

    try:
        raw = invoke_json(deps.llm, ENTITY_EXTRACTION_SYSTEM_PROMPT, payload)
        scoped = rules.validate_extraction_result(raw, question=question)
    except QueryExpansionError as error:
        if attempts >= deps.max_retries:
            raise
        LOGGER.warning("[expansion] Extraction attempt %d failed: %s", attempts + 1, error)
        return {"attempts": attempts + 1, "error": str(error)}

    return {
        "attempts": attempts + 1,
        "error": None,
        "intent": scoped["intent"],
        "entities": scoped["entities"],
        "direct_response": scoped["direct_response"],
    }


def route_after_extraction(state: ExpansionState) -> str:
    if state.get("error"):
        return "extract_entities"
    if state.get("intent") == "other":
        return "finalize"
    return "resolve_companies"


def _select_company(
    deps: ExpansionDeps, question: str, company_name: str, candidates: list[dict[str, Any]]
) -> dict[str, str | None]:
    user_prompt = json.dumps(
        {"user_question": question, "initial_company_name": company_name, "candidates": candidates},
        ensure_ascii=False,
        indent=2,
    )
    result = invoke_json(deps.llm, COMPANY_RESOLUTION_SYSTEM_PROMPT, user_prompt)
    if not isinstance(result, dict) or set(result) != {"company_code", "company_name"}:
        raise QueryExpansionError("Company resolution response has an invalid schema.")
    for field in ("company_code", "company_name"):
        if result[field] is not None and not isinstance(result[field], str):
            raise QueryExpansionError(f"Resolved {field} must be a string or null.")
    return {
        "company_code": result["company_code"].upper() if result["company_code"] else None,
        "company_name": result["company_name"],
    }


def resolve_companies(state: ExpansionState, deps: ExpansionDeps) -> dict[str, Any]:
    question = state["question"]
    entities = [dict(entity) for entity in state["entities"]]
    rules.reject_inferred_entity_codes(question, entities)

    def by_symbol(code: str) -> Any:
        return _run_tool(deps.lookup_by_symbol, {"stock_symbol": code})

    for entity in entities:
        rules.enrich_entity_from_code(entity, by_symbol)

    for entity in entities:
        name = entity["company_name"]
        if entity.get("_company_code_explicit") or not name:
            continue
        candidates = _run_tool(deps.search_candidates, {"company_name": name})
        if not candidates:
            continue
        resolved = _select_company(deps, question, name, candidates)
        if resolved["company_code"]:
            entity["company_code"] = resolved["company_code"]
        if resolved["company_name"]:
            entity["company_name"] = resolved["company_name"]

    for entity in entities:
        entity.pop("_company_code_explicit", None)
    return {"entities": rules.dedupe_scope_entities(entities)}


def fan_out_plans(state: ExpansionState) -> list[Send] | str:
    entities = state.get("entities") or []
    if not entities:
        return "finalize"
    feedback = _feedback(state)
    return [
        Send(
            "plan_entity",
            PlanEntityInput(
                question=state["question"], entity=entity, entity_index=index, feedback=feedback
            ),
        )
        for index, entity in enumerate(entities)
    ]


def plan_entity(payload: PlanEntityInput, deps: ExpansionDeps) -> dict[str, Any]:
    entity_index = payload["entity_index"]
    user_prompt = json.dumps(
        {
            "question": payload["question"],
            "entity": payload["entity"],
            "supported_metrics": _run_tool(deps.list_metrics, {}),
            "review_feedback": payload.get("feedback"),
        },
        ensure_ascii=False,
        indent=2,
    )

    last_error: QueryExpansionError | None = None
    raw_plan: dict[str, Any] | None = None
    for _ in range(deps.max_retries + 1):
        try:
            raw = invoke_json(deps.llm, ENTITY_PLANNING_SYSTEM_PROMPT, user_prompt)
            raw_plan = rules.validate_entity_plan_response(raw, entity_index=entity_index)
            break
        except QueryExpansionError as error:
            last_error = error
    if raw_plan is None:
        raise last_error  # type: ignore[misc]

    formula_plan = None
    if raw_plan["intent"] == "calculate":
        formula_plan = _run_tool(deps.get_formula_plan, {"metric_key": raw_plan["metric_key"] or ""})
        retrieval_plan = rules.retrieval_plan_from_formula(formula_plan)
        if raw_plan["search_focus"]:
            retrieval_plan["semantic_query"] = raw_plan["search_focus"]
    elif raw_plan["intent"] == "search":
        retrieval_plan = {
            "semantic_query": raw_plan["search_focus"],
            "keywords": raw_plan["keywords"],
            "required_chunk_type": infer_required_chunk_type(
                intent="search",
                semantic_query=raw_plan["search_focus"],
                keywords=raw_plan["keywords"],
            ),
        }
    else:
        retrieval_plan = {"semantic_query": "", "keywords": [], "required_chunk_type": None}

    return {
        "entity_plans": [
            {
                "entity_index": entity_index,
                "intent": raw_plan["intent"],
                "metric_key": raw_plan["metric_key"],
                "formula_plan": formula_plan,
                "retrieval_plan": retrieval_plan,
                "reason": raw_plan["reason"],
            }
        ]
    }


def finalize(state: ExpansionState) -> dict[str, Any]:
    question = state["question"]
    if state.get("intent") == "other":
        result = {
            "intent": "other",
            "entities": [],
            "direct_response": state["direct_response"],
            "entity_plans": [],
        }
        return {"result": rules.validate_result(result, question=question)}

    plans = sorted(state.get("entity_plans") or [], key=lambda plan: plan["entity_index"])
    entities = [
        rules.entity_from_plan(state["entities"][plan["entity_index"]], plan)
        for plan in plans
        if plan["intent"] in {"search", "calculate"}
    ]
    intent = rules.aggregate_intent(plans)
    if intent == "other":
        result = {
            "intent": "other",
            "entities": [],
            "direct_response": NO_INTENT_RESPONSE,
            "entity_plans": plans,
        }
    else:
        result = {"intent": intent, "entities": entities, "direct_response": None, "entity_plans": plans}
    return {"result": rules.validate_result(result, question=question)}
