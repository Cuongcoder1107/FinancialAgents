"""Input validation for the deterministic single-entity Reviewer."""

from __future__ import annotations

from typing import Any


class ReviewerError(RuntimeError):
    """Raised when the Reviewer receives a malformed or cross-entity payload."""


def _matches_entity_index(value: Any, entity_index: int) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, int)
        and value == entity_index
    )


def validate_input(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ReviewerError("Reviewer input must be an object.")

    question = payload.get("question")
    entity_index = payload.get("entity_index")
    entity = payload.get("entity")
    entity_plan = payload.get("entity_plan")
    retrieval_result = payload.get("retrieval_result")
    draft_answer = payload.get("draft_answer")
    intent = entity_plan.get("intent") if isinstance(entity_plan, dict) else None

    if not isinstance(question, str) or not question.strip():
        raise ReviewerError("question must be a non-empty string.")
    if isinstance(entity_index, bool) or not isinstance(entity_index, int) or entity_index < 0:
        raise ReviewerError("entity_index must be a non-negative integer.")
    if not isinstance(entity, dict):
        raise ReviewerError("entity must be an object.")
    if not isinstance(entity_plan, dict) or not isinstance(intent, str) or intent not in {
        "search",
        "calculate",
    }:
        raise ReviewerError("entity_plan.intent must be 'search' or 'calculate'.")
    if not _matches_entity_index(entity_plan.get("entity_index", entity_index), entity_index):
        raise ReviewerError("entity_plan.entity_index does not match entity_index.")
    if intent == "calculate" and not isinstance(entity_plan.get("formula_plan"), dict):
        raise ReviewerError("A calculate entity_plan must contain a formula_plan object.")
    if not isinstance(retrieval_result, dict):
        raise ReviewerError("retrieval_result must be an object.")
    if not _matches_entity_index(retrieval_result.get("entity_index"), entity_index):
        raise ReviewerError("retrieval_result.entity_index does not match entity_index.")
    if retrieval_result.get("status") not in ("retrieved", "needs_evidence", "failed"):
        raise ReviewerError("retrieval_result.status is invalid.")
    if not isinstance(retrieval_result.get("entity"), dict):
        raise ReviewerError("retrieval_result.entity must be an object.")
    groups = retrieval_result.get("evidence_groups")
    if not isinstance(groups, list):
        raise ReviewerError("retrieval_result.evidence_groups must be a list.")
    missing_retrieval_operands = retrieval_result.get("missing_operands", [])
    if not isinstance(missing_retrieval_operands, list) or any(
        not isinstance(name, str) for name in missing_retrieval_operands
    ):
        raise ReviewerError("retrieval_result.missing_operands must be a list of strings.")
    for group_index, group in enumerate(groups):
        if not isinstance(group, dict) or not isinstance(group.get("chunks"), list):
            raise ReviewerError(f"retrieval_result.evidence_groups[{group_index}] is invalid.")
        if group.get("purpose") not in ("operand", "query"):
            raise ReviewerError(
                f"retrieval_result.evidence_groups[{group_index}].purpose is invalid."
            )
        if group.get("purpose") == "operand" and not isinstance(
            group.get("operand_name"), str
        ):
            raise ReviewerError(
                f"retrieval_result.evidence_groups[{group_index}].operand_name is invalid."
            )
        for chunk_index, chunk in enumerate(group["chunks"]):
            if not isinstance(chunk, dict):
                raise ReviewerError(
                    f"retrieval_result.evidence_groups[{group_index}].chunks[{chunk_index}] "
                    "must be an object."
                )
            evidence_id = chunk.get("chunk_id")
            if not isinstance(evidence_id, str) or not evidence_id.strip():
                raise ReviewerError(
                    f"retrieval_result.evidence_groups[{group_index}].chunks[{chunk_index}] "
                    "must have a non-empty chunk_id."
                )

    if not isinstance(draft_answer, dict):
        raise ReviewerError("draft_answer must be an object.")
    if not _matches_entity_index(draft_answer.get("entity_index"), entity_index):
        raise ReviewerError("draft_answer.entity_index does not match entity_index.")
    if not isinstance(draft_answer.get("answer"), str) or not draft_answer["answer"].strip():
        raise ReviewerError("draft_answer.answer must be a non-empty string.")
    if draft_answer.get("status") not in (
        "generated",
        "failed",
        "needs_evidence",
        "needs_data",
        "ambiguous",
    ):
        raise ReviewerError("draft_answer.status is invalid.")
    citations = draft_answer.get("citations")
    if not isinstance(citations, list):
        raise ReviewerError("draft_answer.citations must be a list.")
    for citation_index, citation in enumerate(citations):
        if not isinstance(citation, dict) or not isinstance(citation.get("evidence_id"), str):
            raise ReviewerError(f"draft_answer.citations[{citation_index}] is invalid.")

    solving_result = payload.get("solving_result")
    if intent == "calculate":
        if not isinstance(solving_result, dict):
            raise ReviewerError("A calculate entity requires a solving_result object.")
        if not _matches_entity_index(solving_result.get("entity_index"), entity_index):
            raise ReviewerError("solving_result.entity_index does not match entity_index.")
        if solving_result.get("status") not in (
            "calculated",
            "needs_data",
            "ambiguous",
            "failed",
        ):
            raise ReviewerError("solving_result.status is invalid.")
        solving_citations = solving_result.get("citations", [])
        if not isinstance(solving_citations, list):
            raise ReviewerError("solving_result.citations must be a list.")
        missing_solving_operands = solving_result.get("missing_operands", [])
        if not isinstance(missing_solving_operands, list) or any(
            not isinstance(name, str) for name in missing_solving_operands
        ):
            raise ReviewerError("solving_result.missing_operands must be a list of strings.")
        ambiguous_operands = solving_result.get("ambiguous_operands", [])
        if not isinstance(ambiguous_operands, list):
            raise ReviewerError("solving_result.ambiguous_operands must be a list.")
        for ambiguous_index, ambiguous in enumerate(ambiguous_operands):
            if (
                not isinstance(ambiguous, dict)
                or not isinstance(ambiguous.get("operand_name"), str)
                or not isinstance(ambiguous.get("reason"), str)
                or not ambiguous["reason"].strip()
            ):
                raise ReviewerError(
                    f"solving_result.ambiguous_operands[{ambiguous_index}] is invalid."
                )
        for citation_index, citation in enumerate(solving_citations):
            if (
                not isinstance(citation, dict)
                or not isinstance(citation.get("evidence_id"), str)
                or not isinstance(citation.get("operand_name"), str)
            ):
                raise ReviewerError(f"solving_result.citations[{citation_index}] is invalid.")
    elif solving_result is not None:
        raise ReviewerError("A search entity must not include a solving_result.")

    review_round = payload.get("review_round", 1)
    max_review_rounds = payload.get("max_review_rounds", 2)
    if isinstance(max_review_rounds, bool) or not isinstance(max_review_rounds, int):
        raise ReviewerError("max_review_rounds must be a positive integer.")
    if max_review_rounds < 1:
        raise ReviewerError("max_review_rounds must be a positive integer.")
    if (
        isinstance(review_round, bool)
        or not isinstance(review_round, int)
        or not 1 <= review_round <= max_review_rounds
    ):
        raise ReviewerError("review_round must be between 1 and max_review_rounds.")
    previous_issues = payload.get("previous_issues", [])
    if not isinstance(previous_issues, list) or any(
        not isinstance(issue, dict) for issue in previous_issues
    ):
        raise ReviewerError("previous_issues must be a list of issue objects.")

    evidence_by_id: dict[str, dict[str, Any]] = {}
    evidence_conflicts: list[str] = []
    for group in groups:
        for chunk in group["chunks"]:
            evidence_id = chunk["chunk_id"]
            existing = evidence_by_id.get(evidence_id)
            if existing is None:
                evidence_by_id[evidence_id] = {
                    **chunk,
                    "_review_group_purpose": group.get("purpose"),
                    "_review_group_operand_name": group.get("operand_name"),
                }
            elif any(
                existing.get(key) != chunk.get(key)
                for key in (
                    "text",
                    "source",
                    "page_start",
                    "page_end",
                    "company_code",
                    "company_name",
                    "report_year",
                    "reporting_period",
                    "report_type",
                    "table_unit",
                    "table_header",
                )
            ):
                evidence_conflicts.append(evidence_id)

    return {
        "question": question.strip(),
        "entity_index": entity_index,
        "entity": entity,
        "entity_plan": entity_plan,
        "retrieval_result": retrieval_result,
        "solving_result": solving_result,
        "draft_answer": draft_answer,
        "review_round": review_round,
        "max_review_rounds": max_review_rounds,
        "previous_issues": previous_issues,
        "evidence_by_id": evidence_by_id,
        "evidence_conflicts": sorted(set(evidence_conflicts)),
    }
