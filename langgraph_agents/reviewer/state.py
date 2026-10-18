"""State types for deterministic Reviewer validation."""

from __future__ import annotations

from typing import Any, TypedDict


class ReviewerInput(TypedDict, total=False):
    question: str
    entity_index: int
    entity: dict[str, Any]
    entity_plan: dict[str, Any]
    retrieval_result: dict[str, Any]
    solving_result: dict[str, Any] | None
    generated_answer: dict[str, Any]


class ReviewerOutput(TypedDict, total=False):
    result: dict[str, Any]


class ReviewerState(ReviewerInput, ReviewerOutput, total=False):
    evidence_by_id: dict[str, dict[str, Any]]
    conflicting_evidence_ids: set[str]
    findings: list[dict[str, Any]]
    result: dict[str, Any]
