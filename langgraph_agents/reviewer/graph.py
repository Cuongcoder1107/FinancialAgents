"""Build and invoke the single-entity deterministic Reviewer graph."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from langgraph_agents.reviewer import nodes
from langgraph_agents.reviewer.state import (
    ReviewIssue,
    ReviewerInput,
    ReviewerOutput,
    ReviewerState,
)
from langgraph_agents.solving.run_log import LoggedGraph


def build_reviewer_graph() -> LoggedGraph:
    """Compile validation, deterministic checks, and decision finalization."""

    builder = StateGraph(
        ReviewerState,
        input_schema=ReviewerInput,
        output_schema=ReviewerOutput,
    )
    builder.add_node("validate_input", nodes.validate_and_initialize)
    builder.add_node("deterministic_review", nodes.deterministic_review)
    builder.add_node("finalize_review", nodes.finalize_review)

    builder.add_edge(START, "validate_input")
    builder.add_edge("validate_input", "deterministic_review")
    builder.add_edge("deterministic_review", "finalize_review")
    builder.add_edge("finalize_review", END)
    return LoggedGraph(builder.compile(name="reviewer_agent"), agent="reviewer")


def review_entity(
    *,
    question: str,
    entity_index: int,
    entity: dict[str, Any],
    entity_plan: dict[str, Any],
    retrieval_result: dict[str, Any],
    draft_answer: dict[str, Any],
    solving_result: dict[str, Any] | None = None,
    review_round: int = 1,
    max_review_rounds: int = 2,
    previous_issues: list[ReviewIssue] | None = None,
) -> dict[str, Any]:
    """Review one entity without starting retry orchestration."""

    payload: ReviewerInput = {
        "question": question,
        "entity_index": entity_index,
        "entity": entity,
        "entity_plan": entity_plan,
        "retrieval_result": retrieval_result,
        "draft_answer": draft_answer,
        "solving_result": solving_result,
        "review_round": review_round,
        "max_review_rounds": max_review_rounds,
    }
    if previous_issues is not None:
        payload["previous_issues"] = previous_issues
    return build_reviewer_graph().invoke(payload)
