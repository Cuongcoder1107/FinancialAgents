"""State contract for the LangGraph orchestrator."""

from __future__ import annotations

from typing import Any, TypedDict


class OrchestratorState(TypedDict, total=False):
    session_id: str
    thread_id: str
    user_question: str
    db_path: str | None

    status: str
    current_node: str
    next_action: str
    final_answer: str
    error: dict[str, Any] | None

    retrieval_round: int
    solve_attempt: int
    review_round: int
    max_retrieval_rounds: int
    max_review_rounds: int

    expansion_output: dict[str, Any]
    retrieval_result: dict[str, Any]
    solving_output: dict[str, Any]
    review_output: dict[str, Any]

    agent_run_ids: list[str]
    evidence_ids: list[str]
    operand_evidence_groups: list[dict[str, Any]]
    calculation_ids: list[str]
    review_ids: list[str]
    missing_fields: list[str]
    review_findings: list[dict[str, Any]]
