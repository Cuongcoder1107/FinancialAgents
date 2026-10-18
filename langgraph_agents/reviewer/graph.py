"""Compile the deterministic Reviewer graph."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from langgraph_agents.reviewer import nodes
from langgraph_agents.reviewer.state import ReviewerInput, ReviewerOutput, ReviewerState
from langgraph_agents.solving.run_log import LoggedGraph


def build_reviewer_graph():
    builder = StateGraph(
        ReviewerState,
        input_schema=ReviewerInput,
        output_schema=ReviewerOutput,
    )
    builder.add_node("validate", nodes.validate_node)
    builder.add_node("check_step_1", nodes.check_step_1)
    builder.add_node("check_step_2", nodes.check_step_2)
    builder.add_node("check_step_3", nodes.check_step_3)
    builder.add_node("finalize", nodes.finalize)

    builder.add_edge(START, "validate")
    builder.add_edge("validate", "check_step_1")
    builder.add_conditional_edges(
        "check_step_1",
        nodes.route_after_step_1,
        ["check_step_2", "finalize"],
    )
    builder.add_conditional_edges(
        "check_step_2",
        nodes.route_after_step_2,
        ["check_step_3", "finalize"],
    )
    builder.add_edge("check_step_3", "finalize")
    builder.add_edge("finalize", END)
    return LoggedGraph(builder.compile(name="reviewer_step_3"), agent="reviewer")
