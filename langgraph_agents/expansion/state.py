"""State schema (with reducers) for the Expansion subgraph."""

from __future__ import annotations

from operator import add
from typing import Annotated, Any, TypedDict


class ExpansionInput(TypedDict, total=False):
    question: str
    review_findings: list[dict[str, Any]]
    missing_fields: list[str]


class ExpansionOutput(TypedDict, total=False):
    result: dict[str, Any]


class ExpansionState(ExpansionInput, ExpansionOutput, total=False):
    attempts: int
    error: str | None
    intent: str
    direct_response: str | None
    entities: list[dict[str, Any]]
    # Written in parallel by the per-entity ``plan_entity`` workers (Send fan-out).
    entity_plans: Annotated[list[dict[str, Any]], add]


class PlanEntityInput(TypedDict):
    question: str
    entity: dict[str, Any]
    entity_index: int
    feedback: dict[str, Any] | None
