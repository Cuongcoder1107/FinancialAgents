"""State schema for the Retrieval subgraph."""

from __future__ import annotations

from typing import Annotated, Any, TypedDict


def merge_dicts(left: dict[str, Any] | None, right: dict[str, Any] | None) -> dict[str, Any]:
    return {**(left or {}), **(right or {})}


class RetrievalInput(TypedDict, total=False):
    question: str
    entity_index: int
    entity: dict[str, Any]
    entity_plan: dict[str, Any]


class RetrievalOutput(TypedDict, total=False):
    result: dict[str, Any]


class RetrievalState(RetrievalInput, RetrievalOutput, total=False):
    tasks: list[dict[str, Any]]
    attempt: int
    # Written in parallel by ``retrieve_task`` workers, keyed by task_id (a retry overwrites its key).
    groups: Annotated[dict[str, dict[str, Any]], merge_dicts]


class RetrieveTaskInput(TypedDict):
    task: dict[str, Any]
    entity: dict[str, Any]
