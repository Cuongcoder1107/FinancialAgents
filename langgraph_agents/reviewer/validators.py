"""Input, evidence, citation, and report-scope validation for Reviewer."""

from __future__ import annotations

from typing import Any

from langgraph_agents.shared.schema import normalize_report_type, normalize_reporting_period

SCOPE_FIELDS = ("report_year", "reporting_period", "report_type")
CITATION_METADATA_FIELDS = (
    "source",
    "page_start",
    "page_end",
    "report_year",
    "reporting_period",
    "report_type",
    "table_unit",
)


class ReviewerError(RuntimeError):
    """Raised when Reviewer input or its evidence structure is malformed."""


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
    )
    missing = [field for field in required if field not in payload]
    if missing:
        raise ReviewerError(f"Reviewer input is missing required fields: {missing}.")

    question = payload["question"]
    entity_index = payload["entity_index"]
    entity = payload["entity"]
    entity_plan = payload["entity_plan"]
    retrieval = payload["retrieval_result"]
    generated = payload["generated_answer"]
    solving = payload.get("solving_result")

    if not isinstance(question, str) or not question.strip():
        raise ReviewerError("question must be a non-empty string.")
    if isinstance(entity_index, bool) or not isinstance(entity_index, int) or entity_index < 0:
        raise ReviewerError("entity_index must be a non-negative integer.")
    if not isinstance(entity, dict):
        raise ReviewerError("entity must be an object.")
    if not entity.get("company_code") and not entity.get("company_name"):
        raise ReviewerError("entity must identify a company by code or name.")
    if (
        not isinstance(entity_plan, dict)
        or not isinstance(entity_plan.get("intent"), str)
        or entity_plan["intent"] not in {"search", "calculate"}
    ):
        raise ReviewerError("entity_plan must be a search or calculate plan.")
    if not isinstance(retrieval, dict):
        raise ReviewerError("retrieval_result must be an object.")
    if not isinstance(generated, dict):
        raise ReviewerError("generated_answer must be an object.")
    if solving is not None and not isinstance(solving, dict):
        raise ReviewerError("solving_result must be an object or null.")
    if solving is not None:
        solving_index = solving.get("entity_index")
        if (
            isinstance(solving_index, bool)
            or not isinstance(solving_index, int)
            or solving_index != entity_index
        ):
            raise ReviewerError("solving_result.entity_index does not match entity_index.")
    for field in ("company_code", "company_name", "reporting_period", "report_type"):
        if field in entity and entity[field] is not None and not isinstance(entity[field], str):
            raise ReviewerError(f"entity.{field} must be a string or null.")
    report_year = entity.get("report_year")
    if report_year is not None and (
        isinstance(report_year, bool) or not isinstance(report_year, int)
    ):
        raise ReviewerError("entity.report_year must be an integer or null.")

    retrieval_index = retrieval.get("entity_index")
    if (
        isinstance(retrieval_index, bool)
        or not isinstance(retrieval_index, int)
        or retrieval_index != entity_index
    ):
        raise ReviewerError("retrieval_result.entity_index does not match entity_index.")

    if not isinstance(generated.get("answer"), str) or not generated["answer"].strip():
        raise ReviewerError("generated_answer.answer must be a non-empty string.")
    generated_index = generated.get("entity_index")
    if (
        isinstance(generated_index, bool)
        or not isinstance(generated_index, int)
        or generated_index != entity_index
    ):
        raise ReviewerError("generated_answer.entity_index does not match entity_index.")
    citations = generated.get("citations")
    if not isinstance(citations, list):
        raise ReviewerError("generated_answer.citations must be a list.")
    for index, citation in enumerate(citations):
        if not isinstance(citation, dict):
            raise ReviewerError(f"generated_answer.citations[{index}] must be an object.")
        evidence_id = citation.get("evidence_id")
        if not isinstance(evidence_id, str) or not evidence_id.strip():
            raise ReviewerError(
                f"generated_answer.citations[{index}].evidence_id must be a non-empty string."
            )
        if evidence_id != evidence_id.strip():
            raise ReviewerError(
                f"generated_answer.citations[{index}].evidence_id must not contain surrounding whitespace."
            )

    status = retrieval.get("status")
    if not isinstance(status, str) or status not in {"retrieved", "needs_evidence", "failed"}:
        raise ReviewerError(f"Invalid retrieval_result.status: {status!r}.")
    retrieval_entity = retrieval.get("entity")
    if not isinstance(retrieval_entity, dict):
        raise ReviewerError("retrieval_result.entity must be an object.")
    evidence_groups = retrieval.get("evidence_groups")
    if not isinstance(evidence_groups, list):
        raise ReviewerError("retrieval_result.evidence_groups must be a list.")

    evidence_by_id: dict[str, dict[str, Any]] = {}
    conflicting_evidence_ids: set[str] = set()
    for group_index, group in enumerate(evidence_groups):
        if not isinstance(group, dict):
            raise ReviewerError(
                f"retrieval_result.evidence_groups[{group_index}] must be an object."
            )
        chunks = group.get("chunks")
        if not isinstance(chunks, list):
            raise ReviewerError(
                f"retrieval_result.evidence_groups[{group_index}].chunks must be a list."
            )
        for chunk_index, chunk in enumerate(chunks):
            if not isinstance(chunk, dict):
                raise ReviewerError(
                    f"retrieval_result.evidence_groups[{group_index}].chunks[{chunk_index}] "
                    "must be an object."
                )
            evidence_id = chunk.get("chunk_id")
            if not isinstance(evidence_id, str) or not evidence_id.strip():
                raise ReviewerError(
                    f"retrieval_result.evidence_groups[{group_index}].chunks[{chunk_index}]"
                    ".chunk_id must be a non-empty string."
                )
            existing = evidence_by_id.get(evidence_id)
            if existing is None:
                evidence_by_id[evidence_id] = chunk
            elif any(
                _normalize_evidence_metadata(field, existing.get(field))
                != _normalize_evidence_metadata(field, chunk.get(field))
                for field in (
                    "company_code",
                    "company_name",
                    *CITATION_METADATA_FIELDS,
                )
            ):
                conflicting_evidence_ids.add(evidence_id)

    return {
        "question": question.strip(),
        "entity_index": entity_index,
        "entity": entity,
        "entity_plan": entity_plan,
        "retrieval_result": retrieval,
        "solving_result": solving,
        "generated_answer": generated,
        "evidence_by_id": evidence_by_id,
        "conflicting_evidence_ids": conflicting_evidence_ids,
    }


def _normalize_scope_value(field: str, value: Any) -> Any:
    if value is None:
        return None
    if field == "company_code":
        if not isinstance(value, str):
            return value
        return value.strip().upper() or None
    if field == "company_name":
        if not isinstance(value, str):
            return value
        return " ".join(value.split()).casefold() or None
    if field == "report_year":
        return value
    if field == "reporting_period":
        return normalize_reporting_period(value)
    if field == "report_type":
        return normalize_report_type(value)
    return value


def _scope_findings(
    *,
    expected_entity: dict[str, Any],
    actual_scope: dict[str, Any],
    evidence_id: str | None,
    source_label: str,
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    expected_company_code = _normalize_scope_value(
        "company_code", expected_entity.get("company_code")
    )
    company_field = "company_code" if expected_company_code is not None else "company_name"
    for field in (company_field, *SCOPE_FIELDS):
        expected = _normalize_scope_value(field, expected_entity.get(field))
        if expected is None:
            continue
        actual = _normalize_scope_value(field, actual_scope.get(field))
        if actual is None:
            finding = {
                "category": "scope_unverifiable",
                "field": field,
                "expected": expected,
                "actual": None,
                "reason": f"Không có metadata {field} trong {source_label} để xác minh phạm vi.",
            }
        elif actual != expected:
            finding = {
                "category": "scope_mismatch",
                "field": field,
                "expected": expected,
                "actual": actual,
                "reason": (
                    f"Phạm vi {field} trong {source_label} không khớp entity "
                    f"(mong đợi {expected!r}, nhận được {actual!r})."
                ),
            }
        else:
            continue
        if evidence_id is not None:
            finding["evidence_id"] = evidence_id
        findings.append(finding)
    return findings


def validate_step_1(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Return findings for missing evidence/citations or mismatched report scope."""

    retrieval = payload["retrieval_result"]
    evidence_by_id = payload["evidence_by_id"]
    if retrieval["status"] != "retrieved" or not evidence_by_id:
        reason = (
            "Retrieval chưa hoàn tất thành công (status="
            f"{retrieval['status']!r}) hoặc không trả về evidence chunk hợp lệ."
        )
        return [{"category": "insufficient_evidence", "reason": reason}]

    findings = _scope_findings(
        expected_entity=payload["entity"],
        actual_scope=retrieval["entity"],
        evidence_id=None,
        source_label="retrieval_result.entity",
    )

    citations = payload["generated_answer"]["citations"]
    if not citations:
        findings.append(
            {
                "category": "missing_citation",
                "reason": "Câu trả lời không có citation để xác định evidence nguồn.",
            }
        )
        return findings

    checked_ids: set[str] = set()
    for citation in citations:
        evidence_id = citation["evidence_id"].strip()
        if evidence_id in checked_ids:
            continue
        checked_ids.add(evidence_id)
        chunk = evidence_by_id.get(evidence_id)
        if chunk is None:
            findings.append(
                {
                    "category": "invalid_citation",
                    "evidence_id": evidence_id,
                    "reason": "Citation không trỏ tới evidence chunk trong retrieval result của entity.",
                }
            )
            continue
        if evidence_id in payload["conflicting_evidence_ids"]:
            findings.append(
                {
                    "category": "ambiguous_evidence_metadata",
                    "evidence_id": evidence_id,
                    "reason": (
                        "Các bản ghi evidence trùng ID có metadata phạm vi mâu thuẫn; "
                        "không thể xác minh citation này."
                    ),
                }
            )
            continue
        findings.extend(
            _scope_findings(
                expected_entity=payload["entity"],
                actual_scope=chunk,
                evidence_id=evidence_id,
                source_label=f"evidence {evidence_id!r}",
            )
        )
    return findings


def _normalize_citation_metadata(field: str, value: Any) -> Any:
    if field in {"reporting_period", "report_type"}:
        return _normalize_scope_value(field, value)
    if field in {"source", "table_unit"} and isinstance(value, str):
        return value.strip().casefold()
    return value


def _normalize_evidence_metadata(field: str, value: Any) -> Any:
    if field in {"company_code", "company_name", "reporting_period", "report_type"}:
        return _normalize_scope_value(field, value)
    return _normalize_citation_metadata(field, value)


def _citation_metadata_findings(
    citation: dict[str, Any],
    *,
    evidence_id: str,
    chunk: dict[str, Any],
    citation_source: str,
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for field in CITATION_METADATA_FIELDS:
        cited_value = citation.get(field)
        if cited_value is None:
            continue
        actual_value = chunk.get(field)
        if actual_value is None:
            findings.append(
                {
                    "category": "citation_metadata_unverifiable",
                    "evidence_id": evidence_id,
                    "field": field,
                    "citation_source": citation_source,
                    "expected": cited_value,
                    "actual": None,
                    "reason": (
                        f"Không có metadata {field} trong evidence {evidence_id!r} "
                        f"để đối chiếu với {citation_source}."
                    ),
                }
            )
        elif _normalize_citation_metadata(field, cited_value) != _normalize_citation_metadata(
            field, actual_value
        ):
            findings.append(
                {
                    "category": "citation_metadata_mismatch",
                    "evidence_id": evidence_id,
                    "field": field,
                    "citation_source": citation_source,
                    "expected": actual_value,
                    "actual": cited_value,
                    "reason": (
                        f"Metadata {field} trong {citation_source} không khớp "
                        f"evidence {evidence_id!r}."
                    ),
                }
            )
    return findings


def validate_step_2(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Check that answer and calculation citations share valid retrieved sources."""

    findings: list[dict[str, Any]] = []
    evidence_by_id = payload["evidence_by_id"]
    conflicting_ids = payload["conflicting_evidence_ids"]
    answer_citations = payload["generated_answer"]["citations"]
    answer_ids = {citation["evidence_id"] for citation in answer_citations}

    for citation in answer_citations:
        evidence_id = citation["evidence_id"]
        chunk = evidence_by_id.get(evidence_id)
        if chunk is not None and evidence_id not in conflicting_ids:
            findings.extend(
                _citation_metadata_findings(
                    citation,
                    evidence_id=evidence_id,
                    chunk=chunk,
                    citation_source="generated_answer.citations",
                )
            )

    if payload["entity_plan"]["intent"] != "calculate":
        return findings

    solving = payload.get("solving_result")
    if solving is None:
        findings.append(
            {
                "category": "missing_solving_result",
                "reason": (
                    "Entity có intent calculate nhưng không có kết quả Solving "
                    "để kiểm tra citation operands."
                ),
            }
        )
        return findings

    solving_citations = solving.get("citations", [])
    if not isinstance(solving_citations, list):
        findings.append(
            {
                "category": "invalid_operand_citations",
                "reason": "solving_result.citations phải là một danh sách.",
            }
        )
        return findings

    evidence_ids_by_operand: dict[str, set[str]] = {}
    for group in payload["retrieval_result"]["evidence_groups"]:
        if not isinstance(group, dict) or group.get("purpose") != "operand":
            continue
        operand_name = group.get("operand_name")
        chunks = group.get("chunks")
        if not isinstance(operand_name, str) or not isinstance(chunks, list):
            continue
        evidence_ids_by_operand.setdefault(operand_name, set()).update(
            chunk["chunk_id"]
            for chunk in chunks
            if isinstance(chunk, dict)
            and isinstance(chunk.get("chunk_id"), str)
        )

    formula_plan = payload["entity_plan"].get("formula_plan")
    operands = formula_plan.get("operands") if isinstance(formula_plan, dict) else None
    operand_names: set[str] = set()
    if not isinstance(operands, list):
        findings.append(
            {
                "category": "invalid_calculation_plan",
                "reason": "entity_plan.formula_plan.operands phải là một danh sách.",
            }
        )
    else:
        for index, operand in enumerate(operands):
            name = operand.get("name") if isinstance(operand, dict) else None
            if not isinstance(name, str) or not name.strip():
                findings.append(
                    {
                        "category": "invalid_calculation_plan",
                        "operand_index": index,
                        "reason": "Mỗi operand trong formula_plan phải có name hợp lệ.",
                    }
                )
                continue
            operand_names.add(name)

    cited_operand_names: set[str] = set()
    for index, citation in enumerate(solving_citations):
        if not isinstance(citation, dict):
            findings.append(
                {
                    "category": "invalid_operand_citation",
                    "citation_index": index,
                    "reason": "Citation của operand phải là một object.",
                }
            )
            continue

        operand_name = citation.get("operand_name")
        evidence_id = citation.get("evidence_id")
        if not isinstance(operand_name, str) or not operand_name.strip():
            findings.append(
                {
                    "category": "invalid_operand_citation",
                    "citation_index": index,
                    "reason": "Citation của operand phải có operand_name hợp lệ.",
                }
            )
            continue
        if operand_name not in operand_names:
            findings.append(
                {
                    "category": "unexpected_operand_citation",
                    "citation_index": index,
                    "operand_name": operand_name,
                    "reason": f"Operand {operand_name!r} không có trong formula_plan.",
                }
            )
        cited_operand_names.add(operand_name)

        if (
            not isinstance(evidence_id, str)
            or not evidence_id
            or evidence_id != evidence_id.strip()
        ):
            findings.append(
                {
                    "category": "invalid_operand_citation",
                    "citation_index": index,
                    "operand_name": operand_name,
                    "reason": "Citation của operand phải có evidence_id hợp lệ.",
                }
            )
            continue

        chunk = evidence_by_id.get(evidence_id)
        if chunk is None:
            findings.append(
                {
                    "category": "invalid_operand_citation",
                    "citation_index": index,
                    "operand_name": operand_name,
                    "evidence_id": evidence_id,
                    "reason": "Citation của operand không trỏ tới chunk trong retrieval result.",
                }
            )
            continue
        if evidence_id in conflicting_ids:
            findings.append(
                {
                    "category": "ambiguous_operand_evidence",
                    "citation_index": index,
                    "operand_name": operand_name,
                    "evidence_id": evidence_id,
                    "reason": "Các chunk trùng evidence_id có metadata mâu thuẫn.",
                }
            )
            continue
        if evidence_id not in evidence_ids_by_operand.get(operand_name, set()):
            findings.append(
                {
                    "category": "operand_evidence_mismatch",
                    "citation_index": index,
                    "operand_name": operand_name,
                    "evidence_id": evidence_id,
                    "reason": (
                        f"Evidence {evidence_id!r} không thuộc retrieval group "
                        f"của operand {operand_name!r}."
                    ),
                }
            )
        if evidence_id not in answer_ids:
            findings.append(
                {
                    "category": "operand_citation_not_in_answer",
                    "citation_index": index,
                    "operand_name": operand_name,
                    "evidence_id": evidence_id,
                    "reason": (
                        f"Evidence của operand {operand_name!r} không có trong citations "
                        "của generated answer."
                    ),
                }
            )
        findings.extend(
            _citation_metadata_findings(
                citation,
                evidence_id=evidence_id,
                chunk=chunk,
                citation_source=f"solving_result.citations[{index}]",
            )
        )

    if solving.get("status") == "calculated":
        for operand_name in sorted(operand_names - cited_operand_names):
            findings.append(
                {
                    "category": "missing_operand_citation",
                    "operand_name": operand_name,
                    "reason": (
                        f"Solving báo calculated nhưng operand {operand_name!r} "
                        "không có citation."
                    ),
                }
            )

    return findings
