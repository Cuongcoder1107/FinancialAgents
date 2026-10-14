"""Validation and deterministic checks for Reviewer input and model output."""

from __future__ import annotations

import math
from typing import Any

from langgraph_agents.solving.calculators import get_calculation_tool


class ReviewerError(RuntimeError):
    """Raised when Reviewer input or model output is invalid."""


def validate_input(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ReviewerError("Reviewer input must be an object.")
    required = (
        "question",
        "entity_index",
        "entity",
        "entity_plan",
        "retrieval_result",
        "generated_answer",
        "review_round",
        "max_retrieval_rounds",
    )
    missing = [key for key in required if key not in payload]
    if missing:
        raise ReviewerError(f"Reviewer input is missing required fields: {missing}.")
    if not isinstance(payload["question"], str) or not payload["question"].strip():
        raise ReviewerError("question must be a non-empty string.")
    if (
        isinstance(payload["entity_index"], bool)
        or not isinstance(payload["entity_index"], int)
        or payload["entity_index"] < 0
    ):
        raise ReviewerError("entity_index must be a non-negative integer.")
    if not isinstance(payload["entity"], dict) or not isinstance(payload["entity_plan"], dict):
        raise ReviewerError("entity and entity_plan must be objects.")
    if not isinstance(payload["retrieval_result"], dict):
        raise ReviewerError("retrieval_result must be an object.")
    if not isinstance(payload["generated_answer"], dict):
        raise ReviewerError("generated_answer must be an object.")
    for field in ("review_round", "max_retrieval_rounds"):
        value = payload[field]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ReviewerError(f"{field} must be a non-negative integer.")
    solving_result = payload.get("solving_result")
    if solving_result is not None and not isinstance(solving_result, dict):
        raise ReviewerError("solving_result must be an object or null.")
    evidence_groups = payload["retrieval_result"].get("evidence_groups")
    if not isinstance(evidence_groups, list):
        raise ReviewerError("retrieval_result.evidence_groups must be a list.")
    if payload["retrieval_result"].get("entity_index") != payload["entity_index"]:
        raise ReviewerError("retrieval_result.entity_index does not match entity_index.")
    if payload["review_round"] > payload["max_retrieval_rounds"]:
        raise ReviewerError("review_round cannot exceed max_retrieval_rounds.")
    evidence_by_id: dict[str, dict[str, Any]] = {}
    evidence_by_operand: dict[str, set[str]] = {}
    for group in evidence_groups:
        if not isinstance(group, dict):
            continue
        chunks = group.get("chunks", [])
        if not isinstance(chunks, list):
            raise ReviewerError("Each retrieval evidence group must contain a chunks list.")
        for chunk in chunks:
            if not isinstance(chunk, dict):
                continue
            evidence_id = chunk.get("chunk_id")
            if isinstance(evidence_id, str) and evidence_id:
                evidence_by_id[evidence_id] = chunk
                operand_name = group.get("operand_name")
                if isinstance(operand_name, str):
                    evidence_by_operand.setdefault(operand_name, set()).add(evidence_id)
    return {
        **payload,
        "evidence_by_id": evidence_by_id,
        "evidence_by_operand": evidence_by_operand,
    }


def deterministic_findings(state: dict[str, Any]) -> list[dict[str, Any]]:
    """Return hard validation findings before asking the LLM to judge semantics."""

    findings: list[dict[str, Any]] = []
    answer = state["generated_answer"].get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return [
            {
                "category": "missing_answer",
                "reason": "Generate Answer did not produce a non-empty answer.",
                "required_search_terms": [],
            }
        ]

    if state["retrieval_result"].get("status") == "failed" or not state["evidence_by_id"]:
        return [
            {
                "category": "insufficient_evidence",
                "reason": "No usable retrieved evidence is available to verify the answer.",
                "required_search_terms": [],
            }
        ]

    retrieved_entity = state["retrieval_result"].get("entity")
    if isinstance(retrieved_entity, dict):
        for field in ("company_code", "report_year", "reporting_period", "report_type"):
            expected = state["entity"].get(field)
            actual = retrieved_entity.get(field)
            if expected is not None and actual is not None and actual != expected:
                return [
                    {
                        "category": "scope_mismatch",
                        "reason": (
                            f"Retrieval entity has {field}={actual!r}; expected {expected!r}."
                        ),
                        "required_search_terms": [],
                    }
                ]

    citations = state["generated_answer"].get("citations")
    if not isinstance(citations, list):
        raise ReviewerError("generated_answer.citations must be a list.")
    evidence_by_id = state["evidence_by_id"]
    if evidence_by_id and not citations:
        findings.append(
            {
                "category": "missing_citation",
                "reason": "The answer has no citations despite retrieved evidence.",
                "required_search_terms": [],
            }
        )
    for citation in citations:
        if not isinstance(citation, dict):
            raise ReviewerError("Each generated citation must be an object.")
        evidence_id = citation.get("evidence_id")
        evidence = evidence_by_id.get(evidence_id) if isinstance(evidence_id, str) else None
        if evidence is None:
            findings.append(
                {
                    "category": "invalid_citation",
                    "reason": f"Citation {evidence_id!r} does not refer to retrieved evidence.",
                    "required_search_terms": [],
                }
            )
            continue
        for field in ("company_code", "report_year", "reporting_period", "report_type"):
            expected = state["entity"].get(field)
            actual = evidence.get(field)
            if expected is not None and actual is not None and actual != expected:
                findings.append(
                    {
                        "category": "scope_mismatch",
                        "reason": (
                            f"Cited evidence {evidence_id!r} has {field}={actual!r}; "
                            f"expected {expected!r}."
                        ),
                        "required_search_terms": [],
                    }
                )
                break

    solving = state.get("solving_result")
    plan = state["entity_plan"]
    if plan.get("intent") == "calculate":
        if not isinstance(solving, dict) or solving.get("status") != "calculated":
            formula = plan.get("formula_plan")
            operands = formula.get("operands", []) if isinstance(formula, dict) else []
            missing_operands = (
                solving.get("missing_operands", []) if isinstance(solving, dict) else []
            )
            missing_names = [
                name for name in missing_operands if isinstance(name, str)
            ] if isinstance(missing_operands, list) else []
            if missing_names:
                return [
                    {
                        "category": "missing_calculation_operand",
                        "operand_name": name,
                        "reason": f"Calculation operand {name!r} was not resolved.",
                        "required_search_terms": next(
                            (
                                operand.get("search_terms", [])
                                for operand in operands
                                if isinstance(operand, dict) and operand.get("name") == name
                            ),
                            [],
                        ),
                    }
                    for name in missing_names
                ]
            findings.append(
                {
                    "category": "calculation_unavailable",
                    "reason": "Solving did not produce a calculated result.",
                    "required_search_terms": [],
                }
            )
            return findings
        formula = plan.get("formula_plan")
        if not isinstance(formula, dict) or not isinstance(formula.get("tool_name"), str):
            raise ReviewerError("Calculation review requires a valid formula_plan.")
        calculator = get_calculation_tool(formula["tool_name"])
        inputs = solving.get("calculator_inputs")
        value = solving.get("value")
        if not isinstance(inputs, dict) or set(inputs) != set(calculator.args):
            findings.append(
                {
                    "category": "invalid_calculator_inputs",
                    "reason": "Solving calculator inputs do not match the calculator signature.",
                    "required_search_terms": [],
                }
            )
            return findings
        try:
            expected_value = calculator.invoke(inputs)
        except (TypeError, ValueError) as error:
            findings.append(
                {
                    "category": "calculation_error",
                    "reason": f"Deterministic recalculation failed: {error}",
                    "required_search_terms": [],
                }
            )
            return findings
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not math.isclose(float(expected_value), float(value), rel_tol=1e-9, abs_tol=1e-9)
        ):
            findings.append(
                {
                    "category": "calculation_mismatch",
                    "reason": "Recalculated value does not match the Solving result.",
                    "required_search_terms": [],
                }
            )
            return findings
        unit = solving.get("unit") or ""
        result_text = (
            f"{value:.2f}%"
            if unit == "%"
            else f"{value:.2f} ngày"
            if unit == "ngày"
            else f"{value:.4f} lần"
            if unit == "lần"
            else f"{value:.4f} {unit}".strip()
        )
        if result_text not in answer:
            findings.append(
                {
                    "category": "calculation_answer_mismatch",
                    "reason": "The answer does not preserve the deterministic Solving result.",
                    "required_search_terms": [],
                }
            )
            return findings

        operands = formula.get("operands") or []
        operand_names = {
            operand.get("name")
            for operand in operands
            if isinstance(operand, dict) and isinstance(operand.get("name"), str)
        }
        operand_citations = solving.get("citations")
        if not isinstance(operand_citations, list):
            findings.append(
                {
                    "category": "missing_operand_citations",
                    "reason": "Solving did not return operand citations.",
                    "required_search_terms": [],
                }
            )
            return findings
        cited_operands: set[str] = set()
        required_evidence_ids: set[str] = set()
        answer_evidence_ids = {
            citation.get("evidence_id")
            for citation in citations
            if isinstance(citation, dict) and isinstance(citation.get("evidence_id"), str)
        }
        for citation in operand_citations:
            if not isinstance(citation, dict):
                continue
            name = citation.get("operand_name")
            evidence_id = citation.get("evidence_id")
            if name in operand_names:
                cited_operands.add(name)
                if isinstance(evidence_id, str):
                    required_evidence_ids.add(evidence_id)
            if not isinstance(evidence_id, str) or evidence_id not in evidence_by_id:
                findings.append(
                    {
                        "category": "invalid_operand_citation",
                        "operand_name": name,
                        "reason": f"Solving citation {evidence_id!r} is absent from retrieval evidence.",
                        "required_search_terms": [],
                    }
                )
            elif (
                name in operand_names
                and evidence_id not in state["evidence_by_operand"].get(name, set())
            ):
                findings.append(
                    {
                        "category": "wrong_operand_citation",
                        "operand_name": name,
                        "reason": (
                            f"Evidence {evidence_id!r} was not retrieved for operand {name!r}."
                        ),
                        "required_search_terms": [],
                    }
                )
        for operand in sorted(operand_names - cited_operands):
            findings.append(
                {
                    "category": "missing_operand_citation",
                    "operand_name": operand,
                    "reason": f"No citation was returned for calculation operand {operand!r}.",
                    "required_search_terms": [],
                }
            )
        if not required_evidence_ids.issubset(answer_evidence_ids):
            findings.append(
                {
                    "category": "missing_answer_operand_citations",
                    "reason": "The answer citations omit one or more calculation operand sources.",
                    "required_search_terms": [],
                }
            )
    return findings


def validate_semantic_result(result: Any) -> dict[str, Any]:
    if not isinstance(result, dict) or set(result) != {"decision", "findings"}:
        raise ReviewerError("Semantic review response must contain decision and findings only.")
    if result["decision"] not in {"approved", "needs_retrieval", "rejected"}:
        raise ReviewerError(f"Invalid review decision: {result['decision']!r}.")
    findings = result["findings"]
    if not isinstance(findings, list):
        raise ReviewerError("Semantic review findings must be a list.")
    normalized: list[dict[str, Any]] = []
    for finding in findings:
        if (
            not isinstance(finding, dict)
            or set(finding) - {"category", "operand_name", "reason", "required_search_terms"}
            or not isinstance(finding.get("category"), str)
            or not finding["category"].strip()
            or not isinstance(finding.get("reason"), str)
            or not finding["reason"].strip()
            or not isinstance(finding.get("required_search_terms"), list)
            or (
                finding.get("operand_name") is not None
                and (
                    not isinstance(finding["operand_name"], str)
                    or not finding["operand_name"].strip()
                )
            )
            or any(not isinstance(term, str) or not term.strip() for term in finding["required_search_terms"])
        ):
            raise ReviewerError("Semantic review returned a malformed finding.")
        normalized.append(
            {
                "category": finding["category"].strip(),
                "operand_name": finding.get("operand_name"),
                "reason": finding["reason"].strip(),
                "required_search_terms": list(
                    dict.fromkeys(term.strip() for term in finding["required_search_terms"])
                ),
            }
        )
    if result["decision"] == "approved" and normalized:
        raise ReviewerError("An approved review must not contain findings.")
    if result["decision"] != "approved" and not normalized:
        raise ReviewerError("A non-approved review must include at least one finding.")
    return {"decision": result["decision"], "findings": normalized}
