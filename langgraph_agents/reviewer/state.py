"""Input and state schemas for the Reviewer graph."""

from __future__ import annotations

from typing import Any, TypedDict


class ReviewerInput(TypedDict):
    question: str
    entity_index: int
    entity: dict[str, Any]
    entity_plan: dict[str, Any]
    retrieval_result: dict[str, Any]
    solving_result: dict[str, Any] | None
    generated_answer: dict[str, Any]
    review_round: int
    max_retrieval_rounds: int


class ReviewerOutput(TypedDict):
    result: dict[str, Any]


class ReviewerState(ReviewerInput, total=False):
    evidence_by_id: dict[str, dict[str, Any]]
    evidence_by_operand: dict[str, set[str]]
    findings: list[dict[str, Any]]
    decision: str
    semantic_review: dict[str, Any]
