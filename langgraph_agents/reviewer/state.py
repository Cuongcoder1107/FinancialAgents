"""Typed state and output contracts for the single-entity Reviewer."""

from __future__ import annotations

from typing import Any, Literal, NotRequired, TypedDict

ReviewerDecision = Literal["approved", "retry", "unresolved"]
ReviewIssueCategory = Literal[
    "missing_evidence",
    "period_mismatch",
    "statement_version_mismatch",
    "unit_mismatch",
    "calculation_failure",
    "scope_mismatch",
]


class ReviewIssue(TypedDict):
    category: ReviewIssueCategory
    code: str
    message: str
    retryable: bool
    operand_name: NotRequired[str]
    evidence_ids: NotRequired[list[str]]
    search_hints: NotRequired[list[str]]
    review_round: NotRequired[int]


class ReviewerInput(TypedDict):
    question: str
    entity_index: int
    entity: dict[str, Any]
    entity_plan: dict[str, Any]
    retrieval_result: dict[str, Any]
    draft_answer: dict[str, Any]
    solving_result: NotRequired[dict[str, Any] | None]
    review_round: NotRequired[int]
    max_review_rounds: NotRequired[int]
    previous_issues: NotRequired[list[ReviewIssue]]


class ReviewerOutput(TypedDict):
    entity_index: int
    decision: ReviewerDecision
    issues: list[ReviewIssue]
    review_round: int
    approved_answer: dict[str, Any] | None


class ReviewerState(ReviewerInput, total=False):
    evidence_by_id: dict[str, dict[str, Any]]
    evidence_conflicts: list[str]
    issues: list[ReviewIssue]
    decision: ReviewerDecision
    approved_answer: dict[str, Any] | None
