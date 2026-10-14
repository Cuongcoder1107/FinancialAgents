"""Compile the standalone Reviewer agent graph."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from langgraph_agents.shared.chat_model import build_chat_model
from langgraph_agents.solving.run_log import LoggedGraph

from .nodes import (
    deterministic_check,
    finalize,
    route_after_deterministic,
    semantic_review,
    validate_node,
)
from .state import ReviewerInput, ReviewerOutput, ReviewerState


def build_reviewer_graph(*, llm: Any = None):
    """Build the Reviewer subgraph with an injectable semantic-review model."""

    llm = llm or build_chat_model("reviewer", max_tokens=600)
    builder = StateGraph(
        ReviewerState,
        input_schema=ReviewerInput,
        output_schema=ReviewerOutput,
    )
    builder.add_node("validate", validate_node)
    builder.add_node("deterministic_check", deterministic_check)
    builder.add_node("semantic_review", lambda state: semantic_review(state, llm=llm))
    builder.add_node("finalize", finalize)
    builder.add_edge(START, "validate")
    builder.add_edge("validate", "deterministic_check")
    builder.add_conditional_edges(
        "deterministic_check",
        route_after_deterministic,
        ["semantic_review", "finalize"],
    )
    builder.add_edge("semantic_review", "finalize")
    builder.add_edge("finalize", END)
    return LoggedGraph(builder.compile(name="reviewer"), agent="reviewer")
