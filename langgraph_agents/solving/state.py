"""State schemas for the sequential Solving subgraph."""

from __future__ import annotations

from typing import Any, TypedDict


class SolvingInput(TypedDict, total=False):
    question: str
    entity_index: int
    entity: dict[str, Any]
    entity_plan: dict[str, Any]
    retrieval_result: dict[str, Any]


class SolvingOutput(TypedDict, total=False):
    result: dict[str, Any]


class SolvingState(SolvingInput, SolvingOutput, total=False):
    operands: list[dict[str, Any]]
    operand_index: int
    operand_values: dict[str, str]
    operand_units: dict[str, str]
    normalized_values: dict[str, float]
    calculated_inputs: dict[str, float]
    citations: list[dict[str, Any]]
    missing_operands: list[str]
    ambiguous_operands: list[dict[str, Any]]
    status: str
    calculated_value: float
