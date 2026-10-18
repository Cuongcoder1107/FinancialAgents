"""LangGraph nodes for deterministic Reviewer validation."""

from __future__ import annotations

from typing import Any

from langgraph_agents.reviewer import validators
from langgraph_agents.reviewer.state import ReviewerState
from langgraph_agents.solving.run_log import record_agent_event


def validate_node(state: ReviewerState) -> dict[str, Any]:
    record_agent_event("reviewer", "validate_input", "input", dict(state))
    validated = validators.validate_input(dict(state))
    record_agent_event(
        "reviewer",
        "validate_input",
        "output",
        {
            "entity_index": validated["entity_index"],
            "evidence_count": len(validated["evidence_by_id"]),
            "citation_count": len(validated["generated_answer"]["citations"]),
        },
    )
    return validated


def check_step_1(state: ReviewerState) -> dict[str, Any]:
    record_agent_event(
        "reviewer",
        "check_input_evidence_scope",
        "input",
        {
            "entity_index": state["entity_index"],
            "entity": state["entity"],
            "retrieval_result": state["retrieval_result"],
            "citations": state["generated_answer"]["citations"],
        },
    )
    findings = validators.validate_step_1(dict(state))
    output = {"findings": findings}
    record_agent_event("reviewer", "check_input_evidence_scope", "output", output)
    return output


def route_after_step_1(state: ReviewerState) -> str:
    route = "finalize" if state.get("findings") else "check_step_2"
    record_agent_event(
        "reviewer",
        "route_after_step_1",
        "output",
        {"next_node": route},
    )
    return route


def check_step_2(state: ReviewerState) -> dict[str, Any]:
    record_agent_event(
        "reviewer",
        "check_citation_provenance",
        "input",
        {
            "entity_index": state["entity_index"],
            "intent": state["entity_plan"]["intent"],
            "solving_result": state.get("solving_result"),
            "answer_citations": state["generated_answer"]["citations"],
        },
    )
    findings = [
        *(state.get("findings") or []),
        *validators.validate_step_2(dict(state)),
    ]
    output = {"findings": findings}
    record_agent_event("reviewer", "check_citation_provenance", "output", output)
    return output


def route_after_step_2(state: ReviewerState) -> str:
    route = "finalize" if state.get("findings") else "check_step_3"
    record_agent_event(
        "reviewer",
        "route_after_step_2",
        "output",
        {"next_node": route},
    )
    return route


def check_step_3(state: ReviewerState) -> dict[str, Any]:
    record_agent_event(
        "reviewer",
        "check_calculation_result",
        "input",
        {
            "entity_index": state["entity_index"],
            "intent": state["entity_plan"]["intent"],
            "solving_result": state.get("solving_result"),
            "answer": state["generated_answer"]["answer"],
        },
    )
    findings = [
        *(state.get("findings") or []),
        *validators.validate_step_3(dict(state)),
    ]
    output = {"findings": findings}
    record_agent_event("reviewer", "check_calculation_result", "output", output)
    return output


def finalize(state: ReviewerState) -> dict[str, Any]:
    findings = state.get("findings") or []
    accepted = not findings
    result = {
        "entity_index": state["entity_index"],
        "status": "passed_step_3" if accepted else "rejected",
        "findings": findings,
        "answer": state["generated_answer"]["answer"] if accepted else None,
        "citations": state["generated_answer"]["citations"] if accepted else [],
    }
    output = {"result": result}
    record_agent_event("reviewer", "finalize", "output", output)
    return output


def review_entity(state: dict[str, Any], *, reviewer_graph: Any) -> dict[str, Any]:
    """Build Reviewer input from the current pipeline entity and append its review."""

    item = state["queue"][state["cursor"] - 1]
    entity_index = item["entity_index"]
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
        "retrieval_result": (state.get("retrievals") or [])[-1],
        "solving_result": next(
            (
                result
                for result in reversed(state.get("solvings") or [])
                if result.get("entity_index") == entity_index
            ),
            None,
        ),
        "generated_answer": generated_answer,
    }
    record_agent_event("reviewer", "review_entity", "input", payload)
    result = reviewer_graph.invoke(payload)["result"]
    output = {"reviewer_results": [result]}
    record_agent_event("reviewer", "review_entity", "output", output)
    return output
