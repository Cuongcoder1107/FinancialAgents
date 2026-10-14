"""Expansion -> Retrieval integration graph.

START -> expand -> (no entity) finalize
                -> retrieve_entity -> (more entities) retrieve_entity ... -> finalize -> END

``expand`` runs the Expansion subgraph once and turns its plans into an ordered work queue.
``retrieve_entity`` takes one queue item per step and runs the Retrieval subgraph for it, so
each entity is processed in turn and a failing entity does not stop the others.
"""

from __future__ import annotations

import logging
from functools import partial
from operator import add
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from langgraph_agents.expansion.graph import build_expansion_graph
from langgraph_agents.integration.answer_generation import (
    AnswerGenerationError,
    generate_answer,
)
from langgraph_agents.retrieval.errors import RetrievalError
from langgraph_agents.retrieval.graph import build_retrieval_graph
from langgraph_agents.shared.chat_model import build_chat_model
from langgraph_agents.reviewer.graph import build_reviewer_graph
from langgraph_agents.reviewer.validators import ReviewerError
from langgraph_agents.solving.run_log import LoggedGraph, record_agent_event

LOGGER = logging.getLogger(__name__)
MAX_RETRIEVAL_ROUNDS = 2


class ExpansionRetrievalInput(TypedDict, total=False):
    question: str
    review_findings: list[dict[str, Any]]
    missing_fields: list[str]


class ExpansionRetrievalOutput(TypedDict, total=False):
    result: dict[str, Any]


class ExpansionRetrievalState(ExpansionRetrievalInput, ExpansionRetrievalOutput, total=False):
    expansion: dict[str, Any]
    queue: list[dict[str, Any]]
    cursor: int
    retrievals: Annotated[list[dict[str, Any]], add]
    generated_answers: Annotated[list[dict[str, Any]], add]
    reviewer_results: Annotated[list[dict[str, Any]], add]
    review_round: int


def build_work_queue(expansion: dict[str, Any]) -> list[dict[str, Any]]:
    """Pair every search/calculate plan with its entity, keeping the original ``entity_index``."""

    plans = sorted(expansion.get("entity_plans") or [], key=lambda plan: plan["entity_index"])
    plans = [plan for plan in plans if plan["intent"] in {"search", "calculate"}]
    return [
        {"entity_index": plan["entity_index"], "entity": entity, "entity_plan": plan}
        for plan, entity in zip(plans, expansion.get("entities") or [])
    ]


def expand(state: ExpansionRetrievalState, *, expansion_graph: Any) -> dict[str, Any]:
    payload = {
        "question": state["question"],
        "review_findings": state.get("review_findings") or [],
        "missing_fields": state.get("missing_fields") or [],
    }
    record_agent_event("expansion_retrieval", "expand", "input", payload)
    try:
        output = expansion_graph.invoke(payload)
    except Exception as error:
        record_agent_event("expansion_retrieval", "expand", "error", {"error": str(error)})
        raise
    expansion = output["result"]
    result = {"expansion": expansion, "queue": build_work_queue(expansion), "cursor": 0}
    record_agent_event("expansion_retrieval", "expand", "output", result)
    return result


def route_after_expand(state: ExpansionRetrievalState) -> str:
    route = "retrieve_entity" if state.get("queue") else "finalize"
    record_agent_event(
        "expansion_retrieval",
        "route_after_expand",
        "input",
        {"queue_length": len(state.get("queue") or [])},
    )
    record_agent_event("expansion_retrieval", "route_after_expand", "output", {"next_node": route})
    return route


def retrieve_entity(state: ExpansionRetrievalState, *, retrieval_graph: Any) -> dict[str, Any]:
    cursor = state["cursor"]
    item = state["queue"][cursor]
    payload = {"question": state["question"], **item}
    record_agent_event("expansion_retrieval", "retrieve_entity", "input", payload)
    try:
        result = retrieval_graph.invoke(payload)["result"]
    except RetrievalError as error:
        record_agent_event(
            "expansion_retrieval",
            "retrieve_entity",
            "error",
            {"entity_index": item["entity_index"], "error": str(error)},
        )
        LOGGER.error("[expansion_retrieval] entity %s failed: %s", item["entity_index"], error)
        result = {
            "entity_index": item["entity_index"],
            "intent": item["entity_plan"]["intent"],
            "status": "failed",
            "entity": item["entity"],
            "evidence_groups": [],
            "missing_operands": [],
            "error": str(error),
        }
    output = {"retrievals": [result], "cursor": cursor + 1, "review_round": 0}
    record_agent_event("expansion_retrieval", "retrieve_entity", "output", output)
    return output


def route_after_retrieve(state: ExpansionRetrievalState) -> str:
    route = "retrieve_entity" if state["cursor"] < len(state["queue"]) else "finalize"
    record_agent_event(
        "expansion_retrieval",
        "route_after_retrieve",
        "input",
        {"cursor": state["cursor"], "queue_length": len(state["queue"])},
    )
    record_agent_event("expansion_retrieval", "route_after_retrieve", "output", {"next_node": route})
    return route


def route_after_retrieval(state: ExpansionRetrievalState) -> str:
    retrieval = (state.get("retrievals") or [])[-1]
    route = (
        "generate_answer"
        if retrieval.get("intent") == "search"
        else route_after_retrieve(state)
    )
    record_agent_event(
        "expansion_retrieval",
        "route_after_retrieval",
        "input",
        {"intent": retrieval.get("intent"), "status": retrieval.get("status")},
    )
    record_agent_event(
        "expansion_retrieval", "route_after_retrieval", "output", {"next_node": route}
    )
    return route


def generate_entity_answer(
    state: ExpansionRetrievalState, *, answer_llm: Any
) -> dict[str, Any]:
    return generate_answer(state, llm=answer_llm)


def review_entity(
    state: ExpansionRetrievalState,
    *,
    reviewer_graph: Any,
    max_retrieval_rounds: int = 2,
) -> dict[str, Any]:
    item = state["queue"][state["cursor"] - 1]
    entity_index = item["entity_index"]
    retrieval_result = (state.get("retrievals") or [])[-1]
    generated_answer = next(
        result
        for result in reversed(state.get("generated_answers") or [])
        if result.get("entity_index") == entity_index
    )
    payload = {
        "question": state["question"],
        "entity_index": entity_index,
        "entity": item["entity"],
        "entity_plan": item["entity_plan"],
        "retrieval_result": retrieval_result,
        "solving_result": next(
            (
                result
                for result in reversed(state.get("solvings") or [])
                if result.get("entity_index") == entity_index
            ),
            None,
        ),
        "generated_answer": generated_answer,
        "review_round": state.get("review_round", 0),
        "max_retrieval_rounds": max_retrieval_rounds,
    }
    record_agent_event("expansion_retrieval", "review_entity", "input", payload)
    try:
        result = reviewer_graph.invoke(payload)["result"]
    except ReviewerError as error:
        record_agent_event(
            "expansion_retrieval",
            "review_entity",
            "error",
            {"entity_index": entity_index, "error": str(error)},
        )
        raise
    output = {"reviewer_results": [result]}
    record_agent_event("expansion_retrieval", "review_entity", "output", output)
    return output


def route_after_review(state: ExpansionRetrievalState) -> str:
    review = (state.get("reviewer_results") or [])[-1]
    has_search_terms = any(
        finding.get("required_search_terms")
        for finding in review.get("findings", [])
    )
    if (
        review.get("decision") == "needs_retrieval"
        and has_search_terms
        and state.get("review_round", 0) < MAX_RETRIEVAL_ROUNDS
    ):
        route = "retrieve_review_evidence"
    else:
        route = "retrieve_entity" if state["cursor"] < len(state["queue"]) else "finalize"
    record_agent_event(
        "expansion_retrieval",
        "route_after_review",
        "input",
        {
            "decision": review.get("decision"),
            "review_round": state.get("review_round", 0),
            "queue_cursor": state["cursor"],
        },
    )
    record_agent_event("expansion_retrieval", "route_after_review", "output", {"next_node": route})
    return route


def retrieve_review_evidence(
    state: ExpansionRetrievalState, *, retrieval_graph: Any
) -> dict[str, Any]:
    item = state["queue"][state["cursor"] - 1]
    review = (state.get("reviewer_results") or [])[-1]
    plan = dict(item["entity_plan"])
    formula_plan = plan.get("formula_plan")
    operands = (
        [dict(operand) for operand in formula_plan.get("operands", [])]
        if isinstance(formula_plan, dict)
        else []
    )
    retrieval_plan = dict(plan.get("retrieval_plan") or {})
    retrieval_plan["keywords"] = list(retrieval_plan.get("keywords") or [])
    for finding in review.get("findings", []):
        terms = finding.get("required_search_terms", [])
        operand_name = finding.get("operand_name")
        target = next((operand for operand in operands if operand.get("name") == operand_name), None)
        if target is not None:
            target["search_terms"] = list(target.get("search_terms") or []) + terms
        elif operands:
            for operand in operands:
                operand["search_terms"] = list(operand.get("search_terms") or []) + terms
        else:
            retrieval_plan["keywords"].extend(terms)
        retrieval_plan["keywords"].extend(terms)
    if operands and isinstance(formula_plan, dict):
        plan["formula_plan"] = {**formula_plan, "operands": operands}
    retrieval_plan["keywords"] = list(
        dict.fromkeys(term for term in retrieval_plan["keywords"] if term)
    )
    plan["retrieval_plan"] = retrieval_plan
    payload = {
        "question": state["question"],
        "entity_index": item["entity_index"],
        "entity": item["entity"],
        "entity_plan": plan,
    }
    record_agent_event("expansion_retrieval", "retrieve_review_evidence", "input", payload)
    try:
        result = retrieval_graph.invoke(payload)["result"]
    except RetrievalError as error:
        record_agent_event(
            "expansion_retrieval",
            "retrieve_review_evidence",
            "error",
            {"entity_index": item["entity_index"], "error": str(error)},
        )
        LOGGER.error("[expansion_retrieval] supplemental retrieval failed: %s", error)
        result = {
            "entity_index": item["entity_index"],
            "intent": item["entity_plan"]["intent"],
            "status": "failed",
            "entity": item["entity"],
            "evidence_groups": [],
            "missing_operands": [],
            "error": str(error),
        }
    output = {"retrievals": [result], "review_round": state.get("review_round", 0) + 1}
    record_agent_event("expansion_retrieval", "retrieve_review_evidence", "output", output)
    return output


def finalize(state: ExpansionRetrievalState) -> dict[str, Any]:
    record_agent_event("expansion_retrieval", "finalize", "input", dict(state))
    expansion = state["expansion"]
    result = {
        "result": {
            "question": state["question"],
            "intent": expansion["intent"],
            "direct_response": expansion["direct_response"],
            "expansion": expansion,
            "retrievals": sorted(
                state.get("retrievals") or [], key=lambda item: item["entity_index"]
            ),
            "generated_answers": [],
            "reviewer_results": [],
        }
    }
    latest_by_entity = {
        item["entity_index"]: item
        for item in state.get("generated_answers") or []
    }
    latest_reviews = {
        item["entity_index"]: item
        for item in state.get("reviewer_results") or []
    }
    result["result"]["generated_answers"] = [
        latest_by_entity[index] for index in sorted(latest_by_entity)
    ]
    result["result"]["reviewer_results"] = [
        latest_reviews[index] for index in sorted(latest_reviews)
    ]
    generated_answers = [
        latest_by_entity[index]
        for index in sorted(latest_by_entity)
        if latest_reviews.get(index, {}).get("decision") == "approved"
    ]
    answers = [
        item["answer"]
        for item in generated_answers
        if isinstance(item.get("answer"), str)
    ]
    result["result"]["answers"] = answers
    result["result"]["answer"] = (
        "\n".join(answers)
        if answers
        else result["result"]["direct_response"] if not state.get("queue") else None
    )
    record_agent_event("expansion_retrieval", "finalize", "output", result)
    return result


def build_expansion_retrieval_graph(
    *,
    expansion_graph: Any = None,
    retrieval_graph: Any = None,
    answer_llm: Any = None,
    reviewer_graph: Any = None,
):
    """Compile the integration graph; pass pre-built (or fake-backed) subgraphs to override defaults."""

    expansion_graph = expansion_graph or build_expansion_graph()
    retrieval_graph = retrieval_graph or build_retrieval_graph()
    answer_llm = answer_llm or build_chat_model("answer_generation", max_tokens=600)
    reviewer_graph = reviewer_graph or build_reviewer_graph()

    builder = StateGraph(
        ExpansionRetrievalState,
        input_schema=ExpansionRetrievalInput,
        output_schema=ExpansionRetrievalOutput,
    )
    builder.add_node("expand", partial(expand, expansion_graph=expansion_graph))
    builder.add_node("retrieve_entity", partial(retrieve_entity, retrieval_graph=retrieval_graph))
    builder.add_node(
        "generate_answer",
        partial(generate_entity_answer, answer_llm=answer_llm),
    )
    builder.add_node(
        "review_entity",
        partial(review_entity, reviewer_graph=reviewer_graph),
    )
    builder.add_node(
        "retrieve_review_evidence",
        partial(retrieve_review_evidence, retrieval_graph=retrieval_graph),
    )
    builder.add_node("finalize", finalize)

    builder.add_edge(START, "expand")
    builder.add_conditional_edges("expand", route_after_expand, ["retrieve_entity", "finalize"])
    builder.add_conditional_edges(
        "retrieve_entity",
        route_after_retrieval,
        ["generate_answer", "retrieve_entity", "finalize"],
    )
    builder.add_conditional_edges(
        "generate_answer", lambda _state: "review_entity", ["review_entity"]
    )
    builder.add_conditional_edges(
        "review_entity",
        route_after_review,
        ["retrieve_review_evidence", "retrieve_entity", "finalize"],
    )
    builder.add_conditional_edges(
        "retrieve_review_evidence",
        route_after_retrieval,
        ["generate_answer", "retrieve_entity", "finalize"],
    )
    builder.add_edge("finalize", END)
    return LoggedGraph(builder.compile(name="expansion_retrieval"), agent="expansion_retrieval")
