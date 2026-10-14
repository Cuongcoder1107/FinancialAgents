"""Expansion -> Retrieval -> Solving orchestration graph."""

from __future__ import annotations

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
    retrieve_review_evidence,
    retrieve_entity,
    review_entity,
    route_after_review,
    route_after_expand,
    route_after_retrieve,
)
from langgraph_agents.integration.answer_generation import (
    generate_answer,
)
from langgraph_agents.retrieval.graph import build_retrieval_graph
from langgraph_agents.reviewer.graph import build_reviewer_graph
from langgraph_agents.shared.chat_model import build_chat_model
from langgraph_agents.solving.graph import build_solving_graph
from langgraph_agents.solving.run_log import LoggedGraph, record_agent_event
from langgraph_agents.solving.validators import SolvingError


class ExpansionRetrievalSolvingState(ExpansionRetrievalState, total=False):
    solvings: Annotated[list[dict[str, Any]], add]
    generated_answers: Annotated[list[dict[str, Any]], add]
    reviewer_results: Annotated[list[dict[str, Any]], add]


def route_after_retrieval(state: ExpansionRetrievalSolvingState) -> str:
    retrieval = (state.get("retrievals") or [])[-1]
    if retrieval.get("status") == "failed":
        route = "generate_answer"
    elif retrieval.get("intent") == "calculate":
        route = "solve_entity"
    else:
        route = "generate_answer"
    record_agent_event(
        "expansion_retrieval_solving",
        "route_after_retrieval",
        "input",
        {"intent": retrieval.get("intent"), "status": retrieval.get("status")},
    )
    record_agent_event(
        "expansion_retrieval_solving", "route_after_retrieval", "output", {"next_node": route}
    )
    return route


def solve_entity(state: ExpansionRetrievalSolvingState, *, solving_graph: Any) -> dict[str, Any]:
    item = state["queue"][state["cursor"] - 1]
    retrieval_result = (state.get("retrievals") or [])[-1]
    payload = {
        "question": state["question"],
        "entity_index": item["entity_index"],
        "entity": item["entity"],
        "entity_plan": item["entity_plan"],
        "retrieval_result": retrieval_result,
    }
    record_agent_event("expansion_retrieval_solving", "solve_entity", "input", payload)
    try:
        result = solving_graph.invoke(
            payload
        )["result"]
    except SolvingError as error:
        record_agent_event(
            "solving",
            "solve_entity",
            "error",
            {"entity_index": item["entity_index"], "error": str(error)},
        )
        result = {
            "entity_index": item["entity_index"],
            "status": "failed",
            "error": str(error),
        }
    output = {"solvings": [result]}
    record_agent_event("expansion_retrieval_solving", "solve_entity", "output", output)
    return output


def finalize(state: ExpansionRetrievalSolvingState) -> dict[str, Any]:
    record_agent_event("expansion_retrieval_solving", "finalize", "input", dict(state))
    base_result = finalize_expansion_retrieval(state)["result"]
    latest_solvings = {
        item["entity_index"]: item for item in state.get("solvings") or []
    }
    latest_generated = {
        item["entity_index"]: item for item in state.get("generated_answers") or []
    }
    latest_reviews = {
        item["entity_index"]: item for item in state.get("reviewer_results") or []
    }
    solvings = [latest_solvings[index] for index in sorted(latest_solvings)]
    generated_answers = [latest_generated[index] for index in sorted(latest_generated)]
    reviews = [latest_reviews[index] for index in sorted(latest_reviews)]
    answers = [
        latest_generated[index]["answer"]
        for index in sorted(latest_generated)
        if latest_reviews.get(index, {}).get("decision") == "approved"
        and isinstance(latest_generated[index].get("answer"), str)
    ]
    base_result.update(
        {
            "solvings": solvings,
            "generated_answers": generated_answers,
            "reviewer_results": reviews,
            "answers": answers,
            "answer": (
                "\n".join(answers)
                if answers
                else base_result["direct_response"] if not state.get("queue") else None
            ),
        }
    )
    result = {"result": base_result}
    record_agent_event("expansion_retrieval_solving", "finalize", "output", result)
    return result


def build_expansion_retrieval_solving_graph(
    *,
    expansion_graph: Any = None,
    retrieval_graph: Any = None,
    solving_graph: Any = None,
    answer_llm: Any = None,
    reviewer_graph: Any = None,
):
    """Compile the full financial-question pipeline with injectable subgraphs."""

    expansion_graph = expansion_graph or build_expansion_graph()
    retrieval_graph = retrieval_graph or build_retrieval_graph()
    solving_graph = solving_graph or build_solving_graph(
        llm=build_chat_model("solving", max_tokens=600)
    )
    answer_llm = answer_llm or build_chat_model("answer_generation", max_tokens=600)
    reviewer_graph = reviewer_graph or build_reviewer_graph()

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
    builder.add_node(
        "generate_answer",
        lambda state: generate_answer(state, llm=answer_llm),
    )
    builder.add_node(
        "review_entity",
        lambda state: review_entity(state, reviewer_graph=reviewer_graph),
    )
    builder.add_node(
        "retrieve_review_evidence",
        lambda state: retrieve_review_evidence(state, retrieval_graph=retrieval_graph),
    )
    builder.add_node("finalize", finalize)

    builder.add_edge(START, "expand")
    builder.add_conditional_edges("expand", route_after_expand, ["retrieve_entity", "finalize"])
    builder.add_conditional_edges(
        "retrieve_entity", route_after_retrieval, ["retrieve_entity", "solve_entity", "generate_answer", "finalize"]
    )
    builder.add_edge("solve_entity", "generate_answer")
    builder.add_edge("generate_answer", "review_entity")
    builder.add_conditional_edges(
        "review_entity",
        route_after_review,
        ["retrieve_review_evidence", "retrieve_entity", "finalize"],
    )
    builder.add_conditional_edges(
        "retrieve_review_evidence",
        route_after_retrieval,
        ["retrieve_entity", "solve_entity", "generate_answer", "finalize"],
    )
    builder.add_edge("finalize", END)
    return LoggedGraph(
        builder.compile(name="expansion_retrieval_solving"),
        agent="expansion_retrieval_solving",
    )
