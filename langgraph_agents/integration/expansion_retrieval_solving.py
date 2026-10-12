"""Expansion -> Retrieval -> Solving orchestration graph."""

from __future__ import annotations

import logging
from operator import add
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from langgraph_agents.expansion.graph import build_expansion_graph
from langgraph_agents.integration.expansion_retrieval import (
    ExpansionRetrievalInput,
    ExpansionRetrievalOutput,
    ExpansionRetrievalState,
    build_work_queue,
    expand,
    finalize as finalize_expansion_retrieval,
    retrieve_entity,
    route_after_expand,
    route_after_retrieve,
)
from langgraph_agents.retrieval.graph import build_retrieval_graph
from langgraph_agents.shared.chat_model import build_chat_model
from langgraph_agents.solving.graph import build_solving_graph
from langgraph_agents.solving.validators import SolvingError

LOGGER = logging.getLogger(__name__)


class ExpansionRetrievalSolvingState(ExpansionRetrievalState, total=False):
    solvings: Annotated[list[dict[str, Any]], add]


def route_after_retrieval(state: ExpansionRetrievalSolvingState) -> str:
    retrieval = (state.get("retrievals") or [])[-1]
    if retrieval.get("intent") == "calculate" and retrieval.get("status") != "failed":
        return "solve_entity"
    return route_after_retrieve(state)


def solve_entity(state: ExpansionRetrievalSolvingState, *, solving_graph: Any) -> dict[str, Any]:
    item = state["queue"][state["cursor"] - 1]
    retrieval_result = (state.get("retrievals") or [])[-1]
    try:
        result = solving_graph.invoke(
            {
                "question": state["question"],
                "entity_index": item["entity_index"],
                "entity": item["entity"],
                "entity_plan": item["entity_plan"],
                "retrieval_result": retrieval_result,
            }
        )["result"]
    except SolvingError as error:
        LOGGER.error("[expansion_retrieval_solving] entity %s failed: %s", item["entity_index"], error)
        result = {
            "entity_index": item["entity_index"],
            "status": "failed",
            "answer": None,
            "error": str(error),
        }
    return {"solvings": [result]}


def finalize(state: ExpansionRetrievalSolvingState) -> dict[str, Any]:
    base_result = finalize_expansion_retrieval(state)["result"]
    solvings = sorted(state.get("solvings") or [], key=lambda item: item["entity_index"])
    answers = [
        item["answer"]
        for item in solvings
        if item.get("status") == "calculated" and isinstance(item.get("answer"), str)
    ]
    base_result.update(
        {
            "solvings": solvings,
            "answers": answers,
            "answer": "\n".join(answers) if answers else base_result["direct_response"],
        }
    )
    return {"result": base_result}


def build_expansion_retrieval_solving_graph(
    *,
    expansion_graph: Any = None,
    retrieval_graph: Any = None,
    solving_graph: Any = None,
):
    """Compile the full financial-question pipeline with injectable subgraphs."""

    expansion_graph = expansion_graph or build_expansion_graph()
    retrieval_graph = retrieval_graph or build_retrieval_graph()
    solving_graph = solving_graph or build_solving_graph(
        llm=build_chat_model("solving", max_tokens=600)
    )

    builder = StateGraph(
        ExpansionRetrievalSolvingState,
        input_schema=ExpansionRetrievalInput,
        output_schema=ExpansionRetrievalOutput,
    )
    builder.add_node("expand", lambda state: expand(state, expansion_graph=expansion_graph))
    builder.add_node(
        "retrieve_entity",
        lambda state: retrieve_entity(state, retrieval_graph=retrieval_graph),
    )
    builder.add_node("solve_entity", lambda state: solve_entity(state, solving_graph=solving_graph))
    builder.add_node("finalize", finalize)

    builder.add_edge(START, "expand")
    builder.add_conditional_edges("expand", route_after_expand, ["retrieve_entity", "finalize"])
    builder.add_conditional_edges(
        "retrieve_entity", route_after_retrieval, ["retrieve_entity", "solve_entity", "finalize"]
    )
    builder.add_conditional_edges("solve_entity", route_after_retrieve, ["retrieve_entity", "finalize"])
    builder.add_edge("finalize", END)
    return builder.compile(name="expansion_retrieval_solving")

