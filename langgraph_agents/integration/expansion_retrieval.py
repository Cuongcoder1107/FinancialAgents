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
from langgraph_agents.retrieval.errors import RetrievalError
from langgraph_agents.retrieval.graph import build_retrieval_graph

LOGGER = logging.getLogger(__name__)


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


def build_work_queue(expansion: dict[str, Any]) -> list[dict[str, Any]]:
    """Pair every search/calculate plan with its entity, keeping the original ``entity_index``."""

    plans = sorted(expansion.get("entity_plans") or [], key=lambda plan: plan["entity_index"])
    plans = [plan for plan in plans if plan["intent"] in {"search", "calculate"}]
    return [
        {"entity_index": plan["entity_index"], "entity": entity, "entity_plan": plan}
        for plan, entity in zip(plans, expansion.get("entities") or [])
    ]


def expand(state: ExpansionRetrievalState, *, expansion_graph: Any) -> dict[str, Any]:
    output = expansion_graph.invoke(
        {
            "question": state["question"],
            "review_findings": state.get("review_findings") or [],
            "missing_fields": state.get("missing_fields") or [],
        }
    )
    expansion = output["result"]
    return {"expansion": expansion, "queue": build_work_queue(expansion), "cursor": 0}


def route_after_expand(state: ExpansionRetrievalState) -> str:
    return "retrieve_entity" if state.get("queue") else "finalize"


def retrieve_entity(state: ExpansionRetrievalState, *, retrieval_graph: Any) -> dict[str, Any]:
    cursor = state["cursor"]
    item = state["queue"][cursor]
    try:
        result = retrieval_graph.invoke({"question": state["question"], **item})["result"]
    except RetrievalError as error:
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
    return {"retrievals": [result], "cursor": cursor + 1}


def route_after_retrieve(state: ExpansionRetrievalState) -> str:
    return "retrieve_entity" if state["cursor"] < len(state["queue"]) else "finalize"


def finalize(state: ExpansionRetrievalState) -> dict[str, Any]:
    expansion = state["expansion"]
    return {
        "result": {
            "question": state["question"],
            "intent": expansion["intent"],
            "direct_response": expansion["direct_response"],
            "expansion": expansion,
            "retrievals": sorted(state.get("retrievals") or [], key=lambda item: item["entity_index"]),
        }
    }


def build_expansion_retrieval_graph(*, expansion_graph: Any = None, retrieval_graph: Any = None):
    """Compile the integration graph; pass pre-built (or fake-backed) subgraphs to override defaults."""

    expansion_graph = expansion_graph or build_expansion_graph()
    retrieval_graph = retrieval_graph or build_retrieval_graph()

    builder = StateGraph(
        ExpansionRetrievalState,
        input_schema=ExpansionRetrievalInput,
        output_schema=ExpansionRetrievalOutput,
    )
    builder.add_node("expand", partial(expand, expansion_graph=expansion_graph))
    builder.add_node("retrieve_entity", partial(retrieve_entity, retrieval_graph=retrieval_graph))
    builder.add_node("finalize", finalize)

    builder.add_edge(START, "expand")
    builder.add_conditional_edges("expand", route_after_expand, ["retrieve_entity", "finalize"])
    builder.add_conditional_edges(
        "retrieve_entity", route_after_retrieve, ["retrieve_entity", "finalize"]
    )
    builder.add_edge("finalize", END)
    return builder.compile(name="expansion_retrieval")
