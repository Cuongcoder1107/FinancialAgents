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
from langgraph_agents.solving.run_log import record_agent_event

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


def invoke_json(
    llm: BaseChatModel, system_prompt: str, user_content: str, *, step: str
) -> Any:
    """Call the chat model and parse its JSON reply."""

    record_agent_event(
        "expansion", step, "llm_input", {"system_prompt": system_prompt, "user_content": user_content}
    )
    try:
        message = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_content)])
    except Exception as error:
        record_agent_event("expansion", step, "llm_error", {"error": str(error)})
        raise QueryExpansionError(f"LLM call failed: {error}") from error

    content = message.content if isinstance(message.content, str) else json.dumps(message.content)
    record_agent_event("expansion", step, "llm_raw_output", content)
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as error:
        record_agent_event("expansion", step, "json_error", {"error": str(error), "content": content})
        raise QueryExpansionError(f"LLM returned invalid JSON: {error}") from error
    record_agent_event("expansion", step, "llm_parsed_output", parsed)
    return parsed


def _run_tool(tool: Runnable, payload: Any, *, step: str) -> Any:
    tool_name = getattr(tool, "name", type(tool).__name__)
    record_agent_event("expansion", step, "tool_input", {"tool": tool_name, "payload": payload})
    try:
        result = tool.invoke(payload)
    except Exception as error:
        record_agent_event(
            "expansion", step, "tool_error", {"tool": tool_name, "error": str(error)}
        )
        LOGGER.error("[expansion] Tool %s failed: %s", getattr(tool, "name", tool), error)
        raise QueryExpansionError(str(error)) from error
    record_agent_event("expansion", step, "tool_output", {"tool": tool_name, "result": result})
    return result


def extract_entities(state: ExpansionState, deps: ExpansionDeps) -> dict[str, Any]:
    record_agent_event("expansion", "extract_entities", "input", dict(state))
    question = state["question"]
    attempts = state.get("attempts", 0)
    payload: Any = question
    if state.get("error"):
        payload = json.dumps(
            {"question": question, "previous_error": state.get("error")},
            ensure_ascii=False,
        )

    try:
        raw = invoke_json(deps.llm, ENTITY_EXTRACTION_SYSTEM_PROMPT, payload, step="extract_entities")
        scoped = rules.validate_extraction_result(raw, question=question)
    except QueryExpansionError as error:
        record_agent_event("expansion", "extract_entities", "error", {"error": str(error)})
        if attempts >= deps.max_retries:
            raise
        LOGGER.warning("[expansion] Extraction attempt %d failed: %s", attempts + 1, error)
        result = {"attempts": attempts + 1, "error": str(error)}
        record_agent_event("expansion", "extract_entities", "output", result)
        return result

    result = {
        "attempts": attempts + 1,
        "error": None,
        "intent": scoped["intent"],
        "entities": scoped["entities"],
        "direct_response": scoped["direct_response"],
    }
    record_agent_event("expansion", "extract_entities", "output", result)
    return result


def route_after_extraction(state: ExpansionState) -> str:
    if state.get("error"):
        route = "extract_entities"
    elif state.get("intent") == "other":
        route = "finalize"
    else:
        route = "resolve_companies"
    record_agent_event(
        "expansion", "route_after_extraction", "input", {"error": state.get("error"), "intent": state.get("intent")}
    )
    record_agent_event("expansion", "route_after_extraction", "output", {"next_node": route})
    return route


def route_after_start(state: ExpansionState) -> str:
    """Route retry replanning directly, without re-extracting or resolving the entity."""

    route = "replan_entity" if state.get("review_feedback") else "extract_entities"
    record_agent_event("expansion", "route_after_start", "output", {"next_node": route})
    return route


def _select_company(
    deps: ExpansionDeps, question: str, company_name: str, candidates: list[dict[str, Any]]
) -> dict[str, str | None]:
    user_prompt = json.dumps(
        {"user_question": question, "initial_company_name": company_name, "candidates": candidates},
        ensure_ascii=False,
        indent=2,
    )
    result = invoke_json(
        deps.llm, COMPANY_RESOLUTION_SYSTEM_PROMPT, user_prompt, step="resolve_company"
    )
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
    record_agent_event("expansion", "resolve_companies", "input", dict(state))
    question = state["question"]
    entities = [dict(entity) for entity in state["entities"]]
    rules.reject_inferred_entity_codes(question, entities)

    def by_symbol(code: str) -> Any:
        return _run_tool(
            deps.lookup_by_symbol, {"stock_symbol": code}, step="lookup_company_by_symbol"
        )

    for entity in entities:
        rules.enrich_entity_from_code(entity, by_symbol)

    for entity in entities:
        name = entity["company_name"]
        if entity.get("_company_code_explicit") or not name:
            continue
        candidates = _run_tool(
            deps.search_candidates, {"company_name": name}, step="search_company_candidates"
        )
        if not candidates:
            continue
        resolved = _select_company(deps, question, name, candidates)
        if resolved["company_code"]:
            entity["company_code"] = resolved["company_code"]
        if resolved["company_name"]:
            entity["company_name"] = resolved["company_name"]

    for entity in entities:
        entity.pop("_company_code_explicit", None)
    result = {"entities": rules.dedupe_scope_entities(entities)}
    record_agent_event("expansion", "resolve_companies", "output", result)
    return result


def fan_out_plans(state: ExpansionState) -> list[Send] | str:
    record_agent_event(
        "expansion",
        "fan_out_plans",
        "input",
        {"entity_count": len(state.get("entities") or []), "intent": state.get("intent")},
    )
    entities = state.get("entities") or []
    if not entities:
        record_agent_event("expansion", "fan_out_plans", "output", {"next_node": "finalize"})
        return "finalize"
    sends = [
        Send(
            "plan_entity",
            PlanEntityInput(question=state["question"], entity=entity, entity_index=index),
        )
        for index, entity in enumerate(entities)
    ]
    record_agent_event(
        "expansion",
        "fan_out_plans",
        "output",
        {"next_node": "plan_entity", "entity_indexes": list(range(len(entities)))},
    )
    return sends


def plan_entity(payload: PlanEntityInput, deps: ExpansionDeps) -> dict[str, Any]:
    entity_index = payload["entity_index"]
    record_agent_event("expansion", "plan_entity", "input", dict(payload))
    supported_metrics = _run_tool(deps.list_metrics, {}, step="list_supported_metrics")
    planning_payload = {
        "question": payload["question"],
        "entity": payload["entity"],
        "supported_metrics": supported_metrics,
    }
    system_prompt = ENTITY_PLANNING_SYSTEM_PROMPT
    if payload.get("review_feedback"):
        planning_payload["review_feedback"] = payload["review_feedback"]
        planning_payload["previous_plan"] = payload["previous_plan"]
        system_prompt += """

This is a retry planning round for the same entity. Keep its scope, intent, and
calculation metric unchanged. Use review_feedback only to refine retrieval
focus and keywords/search terms; do not broaden company, year, period, or
statement version. For calculate intent, do not replace the metric or formula.
""".strip()
    user_prompt = json.dumps(
        planning_payload,
        ensure_ascii=False,
        indent=2,
    )

    last_error: QueryExpansionError | None = None
    raw_plan: dict[str, Any] | None = None
    for _ in range(deps.max_retries + 1):
        try:
            raw = invoke_json(
                deps.llm, system_prompt, user_prompt, step="plan_entity"
            )
            raw_plan = rules.validate_entity_plan_response(raw, entity_index=entity_index)
            previous_plan = payload.get("previous_plan")
            if previous_plan is not None and (
                raw_plan["intent"] != previous_plan.get("intent")
                or raw_plan["metric_key"] != previous_plan.get("metric_key")
            ):
                raise QueryExpansionError(
                    "Retry planning must preserve the entity intent and calculation metric."
                )
            break
        except QueryExpansionError as error:
            last_error = error
    if raw_plan is None:
        record_agent_event(
            "expansion",
            "plan_entity",
            "error",
            {"entity_index": entity_index, "error": str(last_error)},
        )
        raise last_error  # type: ignore[misc]

    formula_plan = None
    if raw_plan["intent"] == "calculate":
        formula_plan = _run_tool(
            deps.get_formula_plan,
            {"metric_key": raw_plan["metric_key"] or ""},
            step="get_formula_plan",
        )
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

    review_feedback = payload.get("review_feedback") or []
    if raw_plan["intent"] == "calculate" and review_feedback:
        formula_plan = dict(formula_plan)
        formula_operands = []
        for operand in formula_plan.get("operands", []):
            updated_operand = dict(operand)
            hints = [
                hint
                for issue in review_feedback
                if issue.get("operand_name") in (None, operand.get("name"))
                for hint in issue.get("search_hints", [])
                if isinstance(hint, str) and hint.strip()
            ]
            updated_operand["search_terms"] = rules.dedupe_strings(
                [*(updated_operand.get("search_terms") or []), *hints]
            )
            formula_operands.append(updated_operand)
        formula_plan["operands"] = formula_operands
        retrieval_plan = rules.retrieval_plan_from_formula(formula_plan)
        if raw_plan["search_focus"]:
            retrieval_plan["semantic_query"] = raw_plan["search_focus"]
    elif raw_plan["intent"] == "search" and review_feedback:
        hints = [
            hint
            for issue in review_feedback
            for hint in issue.get("search_hints", [])
            if isinstance(hint, str) and hint.strip()
        ]
        retrieval_plan["keywords"] = rules.dedupe_strings(
            [*retrieval_plan.get("keywords", []), *hints]
        )
        if hints:
            retrieval_plan["semantic_query"] = " ".join(
                [retrieval_plan["semantic_query"], *rules.dedupe_strings(hints)]
            )

    result = {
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
    record_agent_event("expansion", "plan_entity", "output", result)
    return result


def replan_entity(state: ExpansionState, deps: ExpansionDeps) -> dict[str, Any]:
    """Replan retrieval for one locked entity using Reviewer feedback."""

    entity = state.get("review_entity")
    previous_plan = state.get("review_entity_plan")
    entity_index = state.get("review_entity_index")
    feedback = state.get("review_feedback")
    if (
        not isinstance(entity, dict)
        or not isinstance(previous_plan, dict)
        or isinstance(entity_index, bool)
        or not isinstance(entity_index, int)
        or not isinstance(feedback, list)
        or not feedback
    ):
        raise QueryExpansionError("Retry replanning requires one entity and non-empty review feedback.")
    planned = plan_entity(
        {
            "question": state["question"],
            "entity": entity,
            "entity_index": entity_index,
            "review_feedback": feedback,
            "previous_plan": previous_plan,
        },
        deps,
    )["entity_plans"][0]
    if planned["intent"] != previous_plan.get("intent"):
        raise QueryExpansionError("Retry planning changed the current entity intent.")
    if planned["intent"] == "calculate":
        if planned.get("metric_key") != previous_plan.get("metric_key"):
            raise QueryExpansionError("Retry planning changed the current calculation metric.")
        previous_formula = previous_plan.get("formula_plan")
        replanned_formula = planned.get("formula_plan")
        if not isinstance(previous_formula, dict) or not isinstance(replanned_formula, dict):
            raise QueryExpansionError("Retry planning cannot preserve the current formula plan.")
        replanned_retrieval = planned["retrieval_plan"]
        feedback_by_operand = {
            operand.get("name"): operand.get("search_terms", [])
            for operand in get_formula_plan_operands(replanned_formula)
        }
        planned["formula_plan"] = dict(previous_formula)
        preserved_operands = []
        for operand in get_formula_plan_operands(previous_formula):
            if isinstance(operand, dict):
                updated_operand = dict(operand)
                updated_operand["search_terms"] = feedback_by_operand.get(
                    operand.get("name"), operand.get("search_terms", [])
                )
                updated_operand["search_terms"] = rules.dedupe_strings(
                    [
                        *(operand.get("search_terms") or []),
                        *updated_operand["search_terms"],
                    ]
                )
                preserved_operands.append(updated_operand)
        planned["formula_plan"]["operands"] = preserved_operands
        planned["retrieval_plan"] = rules.retrieval_plan_from_formula(
            planned["formula_plan"]
        )
        planned["retrieval_plan"]["semantic_query"] = replanned_retrieval[
            "semantic_query"
        ]
        planned["retrieval_plan"]["keywords"] = rules.dedupe_strings(
            [
                *previous_plan.get("retrieval_plan", {}).get("keywords", []),
                *planned["retrieval_plan"].get("keywords", []),
            ]
        )
    elif planned["intent"] == "search":
        planned["retrieval_plan"]["keywords"] = rules.dedupe_strings(
            [
                *previous_plan.get("retrieval_plan", {}).get("keywords", []),
                *planned["retrieval_plan"].get("keywords", []),
            ]
        )
    output = {
        "result": {
            "entity": entity,
            "entity_plan": planned,
            "entity_index": entity_index,
        }
    }
    record_agent_event("expansion", "replan_entity", "output", output)
    return output


def get_formula_plan_operands(formula_plan: dict[str, Any]) -> list[dict[str, Any]]:
    """Return formula operands that are valid objects."""

    return [
        operand
        for operand in formula_plan.get("operands", [])
        if isinstance(operand, dict)
    ]


def finalize(state: ExpansionState) -> dict[str, Any]:
    record_agent_event("expansion", "finalize", "input", dict(state))
    question = state["question"]
    if state.get("intent") == "other":
        result = {
            "intent": "other",
            "entities": [],
            "direct_response": state["direct_response"],
            "entity_plans": [],
        }
        output = {"result": rules.validate_result(result, question=question)}
        record_agent_event("expansion", "finalize", "output", output)
        return output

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
    output = {"result": rules.validate_result(result, question=question)}
    record_agent_event("expansion", "finalize", "output", output)
    return output
