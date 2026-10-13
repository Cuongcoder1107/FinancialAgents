"""Build and invoke the LangGraph Solving subgraph."""

from __future__ import annotations

from functools import partial
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from langgraph_agents.solving import nodes
from langgraph_agents.solving.run_log import LoggedGraph, solving_log_session
from langgraph_agents.solving.state import SolvingInput, SolvingOutput, SolvingState


def build_solving_graph(*, llm: BaseChatModel | None = None):
    """Compile the graph which extracts operands, normalizes inputs, then calculates."""

    deps = nodes.make_deps(llm)
    builder = StateGraph(SolvingState, input_schema=SolvingInput, output_schema=SolvingOutput)
    builder.add_node("validate_input", nodes.validate_and_initialize)
    builder.add_node("extract_operand", partial(nodes.extract_operand, deps=deps))
    builder.add_node("normalize_inputs", partial(nodes.normalize_inputs, deps=deps))
    builder.add_node("calculate", nodes.calculate)
    builder.add_node("finalize", nodes.finalize)

    builder.add_edge(START, "validate_input")
    builder.add_conditional_edges(
        "validate_input", nodes.route_after_validation, ["extract_operand", "finalize"]
    )
    builder.add_conditional_edges(
        "extract_operand",
        nodes.route_after_operand,
        ["extract_operand", "normalize_inputs", "finalize"],
    )
    builder.add_conditional_edges(
        "normalize_inputs", nodes.route_after_normalization, ["calculate", "finalize"]
    )
    builder.add_edge("calculate", "finalize")
    builder.add_edge("finalize", END)
    return LoggedGraph(builder.compile(name="solving_agent"), agent="solving")


def solve_entity(
    *,
    question: str,
    entity_index: int,
    entity: dict[str, Any],
    entity_plan: dict[str, Any],
    retrieval_result: dict[str, Any],
    **graph_kwargs: Any,
) -> dict[str, Any]:
    """Run Solving for one Expansion entity and its Retrieval result."""

    graph = build_solving_graph(**graph_kwargs)
    with solving_log_session():
        return graph.invoke(
            {
                "question": question,
                "entity_index": entity_index,
                "entity": entity,
                "entity_plan": entity_plan,
                "retrieval_result": retrieval_result,
            }
        )["result"]
