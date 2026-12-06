"""Deterministic review checks and decision finalization."""

from __future__ import annotations

import math
from typing import Any

from langgraph_agents.shared.schema import normalize_report_type, normalize_reporting_period
from langgraph_agents.solving.calculators import get_calculation_tool
from langgraph_agents.solving.run_log import record_agent_event
from langgraph_agents.solving.validators import SolvingError, parse_normalized_number

from langgraph_agents.reviewer.state import ReviewIssue, ReviewIssueCategory, ReviewerState
from langgraph_agents.reviewer.validators import validate_input

SCOPE_FIELDS = (
    ("company_code", "scope_mismatch"),
    ("company_name", "scope_mismatch"),
    ("report_year", "period_mismatch"),
    ("reporting_period", "period_mismatch"),
    ("report_type", "statement_version_mismatch"),
)


def validate_and_initialize(state: ReviewerState) -> dict[str, Any]:
    record_agent_event("reviewer", "validate_input", "input", dict(state))
    validated = validate_input(dict(state))
    record_agent_event("reviewer", "validate_input", "output", validated)
    return validated


def _issue(
    state: ReviewerState,
    *,
    category: ReviewIssueCategory,
    code: str,
    message: str,
    retryable: bool,
    operand_name: str | None = None,
    evidence_ids: list[str] | None = None,
    search_hints: list[str] | None = None,
) -> ReviewIssue:
    result: ReviewIssue = {
        "category": category,
        "code": code,
        "message": message,
        "retryable": retryable,
        "evidence_ids": evidence_ids or [],
        "search_hints": search_hints or [],
        "review_round": state["review_round"],
    }
    if operand_name is not None:
        result["operand_name"] = operand_name
    return result


def _unique_issues(issues: list[ReviewIssue]) -> list[ReviewIssue]:
    unique: dict[tuple[Any, ...], ReviewIssue] = {}
    for issue in issues:
        key = (
            issue["category"],
            issue["code"],
            issue.get("operand_name"),
            tuple(issue.get("evidence_ids", [])),
        )
        unique[key] = issue
    return list(unique.values())


def _scope_value(field: str, value: Any) -> Any:
    if field == "reporting_period":
        return normalize_reporting_period(value)
    if field == "report_type":
        return normalize_report_type(value)
    if field == "company_code" or field == "company_name":
        return value.strip().casefold() if isinstance(value, str) else value
    if field == "report_year" and isinstance(value, str) and value.isdigit():
        return int(value)
    return value


def _check_scope(
    state: ReviewerState,
    *,
    actual: dict[str, Any],
    source: str,
    evidence_id: str | None = None,
) -> list[ReviewIssue]:
    issues: list[ReviewIssue] = []
    for field, category in SCOPE_FIELDS:
        expected = state["entity"].get(field)
        if expected is None:
            continue
        observed = actual.get(field)
        if observed is None:
            issues.append(
                _issue(
                    state,
                    category=category,
                    code="scope_unverified",
                    message=f"{source} does not provide {field} needed to verify the entity scope.",
                    retryable=True,
                    evidence_ids=[evidence_id] if evidence_id else [],
                )
            )
        elif _scope_value(field, expected) != _scope_value(field, observed):
            issues.append(
                _issue(
                    state,
                    category=category,
                    code="scope_mismatch",
                    message=f"{source} has {field}={observed!r}, expected {expected!r}.",
                    retryable=True,
                    evidence_ids=[evidence_id] if evidence_id else [],
                )
            )
    return issues


def _check_citation_metadata(
    state: ReviewerState,
    *,
    citation: dict[str, Any],
    chunk: dict[str, Any],
    evidence_id: str,
    source: str,
) -> list[ReviewIssue]:
    issues: list[ReviewIssue] = []
    for field, category in SCOPE_FIELDS:
        cited_value = citation.get(field)
        source_value = chunk.get(field)
        if cited_value is None or source_value is None:
            continue
        if _scope_value(field, cited_value) != _scope_value(field, source_value):
            issues.append(
                _issue(
                    state,
                    category=category,
                    code="citation_metadata_mismatch",
                    message=f"{source} metadata for {field} conflicts with evidence {evidence_id!r}.",
                    retryable=False,
                    evidence_ids=[evidence_id],
                )
            )
    return issues


def _operand_hints(operand: dict[str, Any]) -> list[str]:
    hints: list[str] = []
    description = operand.get("description")
    search_terms = operand.get("search_terms")
    if isinstance(description, str) and description.strip():
        hints.append(description.strip())
    if isinstance(search_terms, list):
        hints.extend(item.strip() for item in search_terms if isinstance(item, str) and item.strip())
    return list(dict.fromkeys(hints))


def _check_retrieval(state: ReviewerState) -> list[ReviewIssue]:
    retrieval = state["retrieval_result"]
    issues: list[ReviewIssue] = []
    chunks_by_id = state["evidence_by_id"]
    if retrieval["status"] == "failed" or not chunks_by_id:
        issues.append(
            _issue(
                state,
                category="missing_evidence",
                code="evidence_unavailable",
                message="Retrieval did not provide evidence for this entity.",
                retryable=True,
                search_hints=[state["question"]],
            )
        )
    elif retrieval["status"] == "needs_evidence" and state["entity_plan"]["intent"] == "search":
        issues.append(
            _issue(
                state,
                category="missing_evidence",
                code="retrieval_incomplete",
                message="Retrieval marked this search entity as needing more evidence.",
                retryable=True,
                search_hints=[state["question"]],
            )
        )
    issues.extend(
        _check_scope(
            state,
            actual=retrieval["entity"],
            source="retrieval_result.entity",
        )
    )

    if state["evidence_conflicts"]:
        for evidence_id in state["evidence_conflicts"]:
            issues.append(
                _issue(
                    state,
                    category="missing_evidence",
                    code="evidence_id_conflict",
                    message=f"Evidence ID {evidence_id!r} has conflicting content or metadata.",
                    retryable=True,
                    evidence_ids=[evidence_id],
                )
            )

    draft_citations = state["draft_answer"].get("citations", [])
    cited_ids = {citation["evidence_id"] for citation in draft_citations}
    if chunks_by_id and not cited_ids:
        issues.append(
            _issue(
                state,
                category="missing_evidence",
                code="missing_citation",
                message="The draft answer does not cite any retrieved evidence.",
                retryable=True,
                search_hints=[state["question"]],
            )
        )
    for evidence_id in sorted(cited_ids):
        chunk = chunks_by_id.get(evidence_id)
        if chunk is None:
            issues.append(
                _issue(
                    state,
                    category="missing_evidence",
                    code="invalid_citation",
                    message=f"Draft citation {evidence_id!r} is not in this retrieval result.",
                    retryable=False,
                    evidence_ids=[evidence_id],
                )
            )
            continue
        issues.extend(
            _check_scope(
                state,
                actual=chunk,
                source=f"evidence {evidence_id!r}",
                evidence_id=evidence_id,
            )
        )
        for citation in draft_citations:
            if citation["evidence_id"] == evidence_id:
                issues.extend(
                    _check_citation_metadata(
                        state,
                        citation=citation,
                        chunk=chunk,
                        evidence_id=evidence_id,
                        source="Draft citation",
                    )
                )
    return issues


def _check_answer_status(state: ReviewerState) -> list[ReviewIssue]:
    draft_status = state["draft_answer"]["status"]
    if state["entity_plan"]["intent"] == "search":
        if draft_status == "generated":
            return []
        return [
            _issue(
                state,
                category="missing_evidence",
                code="answer_not_generated",
                message=f"Answer generation returned status {draft_status!r}.",
                retryable=True,
            )
        ]

    solving = state["solving_result"]
    if solving["status"] == "failed":
        expected_status = "failed"
    elif not any(
        group.get("chunks")
        for group in state["retrieval_result"]["evidence_groups"]
    ):
        expected_status = "needs_evidence"
    else:
        expected_status = {
            "calculated": "generated",
            "needs_data": "needs_data",
            "ambiguous": "ambiguous",
        }[solving["status"]]
    if draft_status == expected_status:
        return []
    return [
        _issue(
            state,
            category="calculation_failure",
            code="answer_status_mismatch",
            message=(
                f"Draft answer status {draft_status!r} does not match the expected "
                f"status {expected_status!r} for Solving."
            ),
            retryable=False,
        )
    ]


def _check_calculation(state: ReviewerState) -> list[ReviewIssue]:
    solving = state.get("solving_result")
    if solving is None:
        return []

    issues: list[ReviewIssue] = []
    retrieval = state["retrieval_result"]
    formula_plan = state["entity_plan"].get("formula_plan")
    if not isinstance(formula_plan, dict):
        return [
            _issue(
                state,
                category="calculation_failure",
                code="invalid_formula_plan",
                message="The calculate plan does not contain a formula plan.",
                retryable=False,
            )
        ]

    operands = formula_plan.get("operands")
    if not isinstance(operands, list) or any(not isinstance(item, dict) for item in operands):
        return [
            _issue(
                state,
                category="calculation_failure",
                code="invalid_formula_plan",
                message="The formula plan has no valid operand list.",
                retryable=False,
            )
        ]
    operands_by_name = {
        item["name"]: item
        for item in operands
        if isinstance(item.get("name"), str) and item["name"].strip()
    }
    if len(operands_by_name) != len(operands):
        return [
            _issue(
                state,
                category="calculation_failure",
                code="invalid_formula_plan",
                message="The formula plan contains an invalid or duplicate operand name.",
                retryable=False,
            )
        ]
    planned_result_unit = formula_plan.get("result_unit")
    if not isinstance(planned_result_unit, str) or not planned_result_unit.strip():
        return [
            _issue(
                state,
                category="calculation_failure",
                code="invalid_formula_plan",
                message="The formula plan must declare a non-empty result_unit.",
                retryable=False,
            )
        ]
    tool_name = formula_plan.get("tool_name")
    if not isinstance(tool_name, str) or not tool_name.strip():
        return [
            _issue(
                state,
                category="calculation_failure",
                code="invalid_formula_plan",
                message="The formula plan has no calculator tool name.",
                retryable=False,
            )
        ]
    try:
        calculator = get_calculation_tool(tool_name)
    except ValueError:
        return [
            _issue(
                state,
                category="calculation_failure",
                code="unsupported_calculator",
                message=f"Calculator {tool_name!r} is not registered.",
                retryable=False,
            )
        ]
    if set(operands_by_name) != set(calculator.args):
        return [
            _issue(
                state,
                category="calculation_failure",
                code="invalid_formula_plan",
                message="Formula-plan operands do not match the registered calculator arguments.",
                retryable=False,
            )
        ]

    missing_operands = set(retrieval.get("missing_operands") or [])
    missing_operands.update(solving.get("missing_operands") or [])
    for operand in operands:
        name = operand.get("name")
        matching_groups = [
            group
            for group in retrieval["evidence_groups"]
            if group.get("purpose") == "operand" and group.get("operand_name") == name
        ]
        chunks = [
            chunk
            for group in matching_groups
            for chunk in group["chunks"]
            if isinstance(chunk, dict)
        ]
        if not chunks:
            missing_operands.add(name)
        citations = [
            citation
            for citation in solving.get("citations", [])
            if citation.get("operand_name") == name
        ]
        operand_evidence_ids = {chunk["chunk_id"] for chunk in chunks}
        invalid_citations = [
            citation for citation in citations
            if citation["evidence_id"] not in operand_evidence_ids
        ]
        if invalid_citations:
            issues.append(
                _issue(
                    state,
                    category="missing_evidence",
                    code="citation_wrong_operand",
                    message=f"Solving citation for {name!r} does not belong to that operand's evidence group.",
                    retryable=False,
                    operand_name=name,
                    evidence_ids=[
                        citation["evidence_id"] for citation in invalid_citations
                    ],
                )
            )
        if not citations and solving.get("status") == "calculated":
            issues.append(
                _issue(
                    state,
                    category="missing_evidence",
                    code="operand_not_cited",
                    message=f"Calculated operand {name!r} has no source citation.",
                    retryable=True,
                    operand_name=name,
                    search_hints=_operand_hints(operand),
                )
            )

    for name in sorted(missing_operands):
        operand = operands_by_name.get(name, {"name": name})
        issues.append(
            _issue(
                state,
                category="missing_evidence",
                code="missing_operand",
                message=f"Required operand {name!r} has no retrieved evidence.",
                retryable=True,
                operand_name=name,
                search_hints=_operand_hints(operand),
            )
        )

    if solving.get("status") != "calculated":
        if solving.get("status") == "needs_data" and missing_operands:
            return issues
        if solving.get("status") == "ambiguous":
            ambiguous_operands = solving.get("ambiguous_operands") or []
            if not ambiguous_operands:
                issues.append(
                    _issue(
                        state,
                        category="calculation_failure",
                        code="solving_ambiguous",
                        message="Solving could not select unambiguous operand values.",
                        retryable=False,
                    )
                )
                return issues
            for ambiguous in ambiguous_operands:
                name = ambiguous["operand_name"]
                if name in operands_by_name:
                    operand = operands_by_name[name]
                    evidence_ids = [
                        chunk["chunk_id"]
                        for group in retrieval["evidence_groups"]
                        if group.get("purpose") == "operand"
                        and group.get("operand_name") == name
                        for chunk in group["chunks"]
                    ]
                    issues.append(
                        _issue(
                            state,
                            category="missing_evidence",
                            code="ambiguous_operand",
                            message=(
                                f"Solving could not select a value for {name!r}: "
                                f"{ambiguous['reason']}"
                            ),
                            retryable=True,
                            operand_name=name,
                            evidence_ids=evidence_ids,
                            search_hints=_operand_hints(operand),
                        )
                    )
                else:
                    issues.append(
                        _issue(
                            state,
                            category="calculation_failure",
                            code="solving_ambiguous",
                            message=(
                                f"Solving could not resolve {name!r}: "
                                f"{ambiguous['reason']}"
                            ),
                            retryable=False,
                            operand_name=name,
                        )
                    )
            return issues
        issues.append(
            _issue(
                state,
                category="calculation_failure",
                code="solving_not_calculated",
                message=f"Solving returned status {solving.get('status')!r}, not 'calculated'.",
                retryable=False,
            )
        )
        return issues
    if missing_operands:
        return issues

    calculator_inputs = solving.get("calculator_inputs")
    if not isinstance(calculator_inputs, dict) or set(calculator_inputs) != set(calculator.args):
        return issues + [
            _issue(
                state,
                category="calculation_failure",
                code="invalid_calculator_inputs",
                message="Solving calculator_inputs do not match the registered calculator arguments.",
                retryable=False,
            )
        ]

    operand_values = solving.get("operand_values")
    operand_units = solving.get("operand_units")
    if not isinstance(operand_values, dict) or not isinstance(operand_units, dict):
        return issues + [
            _issue(
                state,
                category="unit_mismatch",
                code="missing_operand_units",
                message="Solving did not provide operand values and source units.",
                retryable=False,
            )
        ]
    currencies: set[str] = set()
    for name in calculator.args:
        value_text = operand_values.get(name)
        table_unit = operand_units.get(name)
        if not isinstance(value_text, str) or not isinstance(table_unit, str):
            issues.append(
                _issue(
                    state,
                    category="unit_mismatch",
                    code="missing_operand_units",
                    message=f"Source value or unit is missing for operand {name!r}.",
                    retryable=False,
                    operand_name=name,
                )
            )
            continue
        try:
            normalized_value, currency = parse_normalized_number(value_text, table_unit)
        except SolvingError as error:
            issues.append(
                _issue(
                    state,
                    category="unit_mismatch",
                    code="unsupported_operand_unit",
                    message=f"Cannot verify unit for operand {name!r}: {error}",
                    retryable=False,
                    operand_name=name,
                )
            )
            continue
        currencies.add(currency)
        if (
            isinstance(calculator_inputs[name], bool)
            or not isinstance(calculator_inputs[name], (int, float))
            or not math.isfinite(calculator_inputs[name])
            or not math.isclose(
                float(calculator_inputs[name]), normalized_value, rel_tol=1e-9, abs_tol=1e-9
            )
        ):
            issues.append(
                _issue(
                    state,
                    category="unit_mismatch",
                    code="normalization_mismatch",
                    message=f"Calculator input for {name!r} does not match its source value and unit.",
                    retryable=False,
                    operand_name=name,
                )
            )
    cited_solver_ids = {
        citation["evidence_id"] for citation in solving.get("citations", [])
    }
    for citation in solving.get("citations", []):
        evidence_id = citation["evidence_id"]
        if citation["operand_name"] not in operands_by_name:
            issues.append(
                _issue(
                    state,
                    category="missing_evidence",
                    code="citation_unknown_operand",
                    message=f"Solving citation refers to unknown operand {citation['operand_name']!r}.",
                    retryable=False,
                    operand_name=citation["operand_name"],
                    evidence_ids=[evidence_id],
                )
            )
        chunk = state["evidence_by_id"].get(evidence_id)
        if chunk is not None:
            issues.extend(
                _check_citation_metadata(
                    state,
                    citation=citation,
                    chunk=chunk,
                    evidence_id=evidence_id,
                    source="Solving citation",
                )
            )
    for evidence_id in sorted(cited_solver_ids):
        if evidence_id not in state["evidence_by_id"]:
            issues.append(
                _issue(
                    state,
                    category="missing_evidence",
                    code="invalid_solving_citation",
                    message=f"Solving citation {evidence_id!r} is not in this retrieval result.",
                    retryable=False,
                    evidence_ids=[evidence_id],
                )
            )
    draft_citation_ids = {
        citation["evidence_id"] for citation in state["draft_answer"].get("citations", [])
    }
    for evidence_id in sorted(cited_solver_ids - draft_citation_ids):
        issues.append(
            _issue(
                state,
                category="missing_evidence",
                code="answer_omits_calculation_citation",
                message=f"The draft answer omits calculation citation {evidence_id!r}.",
                retryable=True,
                evidence_ids=[evidence_id],
            )
        )
    if len(currencies) > 1:
        issues.append(
            _issue(
                state,
                category="unit_mismatch",
                code="incompatible_currencies",
                message="Formula operands use incompatible currencies.",
                retryable=False,
            )
        )
    expected_unit = planned_result_unit
    if planned_result_unit == "currency" and len(currencies) == 1:
        expected_unit = next(iter(currencies))
    if solving.get("unit") != expected_unit:
        issues.append(
            _issue(
                state,
                category="unit_mismatch",
                code="result_unit_mismatch",
                message="Solving result unit does not match the formula plan.",
                retryable=False,
            )
        )
    if any(issue["category"] == "unit_mismatch" for issue in issues):
        return issues

    result_value = solving.get("value")
    if (
        isinstance(result_value, bool)
        or not isinstance(result_value, (int, float))
        or not math.isfinite(result_value)
    ):
        return issues + [
            _issue(
                state,
                category="calculation_failure",
                code="invalid_calculation_result",
                message="Solving returned a non-finite or non-numeric result.",
                retryable=False,
            )
        ]
    try:
        recomputed = calculator.invoke(calculator_inputs)
    except (ArithmeticError, TypeError, ValueError) as error:
        return issues + [
            _issue(
                state,
                category="calculation_failure",
                code="calculation_replay_failed",
                message=f"Could not replay calculator {tool_name!r}: {error}",
                retryable=False,
            )
        ]
    if (
        isinstance(recomputed, bool)
        or not isinstance(recomputed, (int, float))
        or not math.isfinite(recomputed)
        or not math.isclose(float(recomputed), float(result_value), rel_tol=1e-9, abs_tol=1e-9)
    ):
        issues.append(
            _issue(
                state,
                category="calculation_failure",
                code="calculation_result_mismatch",
                message="The stored calculation result does not match deterministic recomputation.",
                retryable=False,
            )
        )
        return issues

    unit = solving.get("unit") or ""
    if unit == "%":
        required_result = f"{result_value:.2f}%"
    elif unit == "ngày":
        required_result = f"{result_value:.2f} ngày"
    elif unit == "lần":
        required_result = f"{result_value:.4f} lần"
    else:
        required_result = f"{result_value:.4f} {unit}".strip()
    if required_result not in state["draft_answer"]["answer"]:
        issues.append(
            _issue(
                state,
                category="calculation_failure",
                code="answer_result_mismatch",
                message="The draft answer does not include the deterministic calculation result.",
                retryable=False,
            )
        )
    return issues


def deterministic_review(state: ReviewerState) -> dict[str, Any]:
    record_agent_event("reviewer", "deterministic_review", "input", dict(state))
    issues = _check_retrieval(state)
    issues.extend(_check_answer_status(state))
    if state["entity_plan"]["intent"] == "calculate":
        issues.extend(_check_calculation(state))
    result = {"issues": _unique_issues(issues)}
    record_agent_event("reviewer", "deterministic_review", "output", result)
    return result


def finalize_review(state: ReviewerState) -> dict[str, Any]:
    issues = state.get("issues", [])
    if not issues:
        decision = "approved"
        approved_answer = {
            "answer": state["draft_answer"]["answer"],
            "citations": state["draft_answer"]["citations"],
        }
    elif (
        state["review_round"] < state["max_review_rounds"]
        and all(issue["retryable"] for issue in issues)
    ):
        decision = "retry"
        approved_answer = None
    else:
        decision = "unresolved"
        approved_answer = None
    result = {
        "entity_index": state["entity_index"],
        "decision": decision,
        "issues": issues,
        "review_round": state["review_round"],
        "approved_answer": approved_answer,
    }
    record_agent_event("reviewer", "finalize_review", "output", result)
    return result
