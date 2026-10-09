"""Review a financial answer/calculation using caller-supplied context."""

from __future__ import annotations

import json
from typing import Any

from agents.reviewer.schema import (
    FINDING_KEYS,
    REVIEW_ACTIONS,
    REVIEW_CATEGORIES,
    REVIEW_KEYS,
    REVIEW_SEVERITIES,
    REVIEW_VERDICTS,
)
from skills.reviewer_prompt import REVIEWER_SYSTEM_PROMPT
from agents.shared.llm_client import LLMClientError, chat_json, load_dotenv


class ReviewerAgentError(RuntimeError):
    """Raised when the reviewer cannot produce a valid verdict."""


def _normalize_evidence(evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not isinstance(evidence, list):
        raise ReviewerAgentError("evidence must be a list of evidence objects.")

    normalized = []
    seen_ids = set()
    for index, item in enumerate(evidence):
        if not isinstance(item, dict):
            raise ReviewerAgentError(f"evidence[{index}] must be an object.")
        evidence_id = item.get("evidence_id")
        text = item.get("raw_text", item.get("text"))
        if not isinstance(evidence_id, str) or not evidence_id.strip():
            raise ReviewerAgentError(f"evidence[{index}].evidence_id must be non-empty.")
        if evidence_id in seen_ids:
            raise ReviewerAgentError(f"Duplicate evidence_id: {evidence_id}.")
        if text is not None and not isinstance(text, str):
            raise ReviewerAgentError(f"evidence[{index}].text/raw_text must be a string when supplied.")
        seen_ids.add(evidence_id)
        normalized.append(
            {
                "evidence_id": evidence_id,
                "text": text,
                "source": item.get("source"),
                "company_code": item.get("company_code"),
                "company_name": item.get("company_name"),
                "report_year": item.get("report_year"),
                "reporting_period": item.get("reporting_period"),
                "report_type": item.get("report_type"),
                "page_start": item.get("page_start"),
                "page_end": item.get("page_end"),
            }
        )
    return normalized


def _normalize_optional_mapping(name: str, value: dict[str, Any] | None) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ReviewerAgentError(f"{name} must be an object when supplied.")
    return value


def _build_messages(
    question: str,
    answer: dict[str, Any],
    evidence: list[dict[str, Any]],
    *,
    tool_trace: dict[str, Any],
    prior_findings: list[dict[str, Any]],
) -> list[dict[str, str]]:
    user_payload = {
        "question": question,
        "answer_or_calculation": answer,
        "evidence": evidence,
        "tool_trace": tool_trace,
        "prior_findings": prior_findings,
    }
    return [
        {"role": "system", "content": REVIEWER_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False, indent=2)},
    ]


def _validate_string_list(name: str, value: Any) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) or not item.strip() for item in value):
        raise ReviewerAgentError(f"{name} must be a list of non-empty strings.")
    return [item.strip() for item in value]


def _validate_findings(findings: Any, evidence_ids: set[str]) -> list[dict[str, Any]]:
    if not isinstance(findings, list):
        raise ReviewerAgentError("findings must be a list.")

    validated = []
    for index, finding in enumerate(findings):
        if not isinstance(finding, dict):
            raise ReviewerAgentError(f"findings[{index}] must be an object.")
        missing = FINDING_KEYS - set(finding)
        unknown = set(finding) - FINDING_KEYS
        if missing or unknown:
            raise ReviewerAgentError(
                f"Invalid finding keys at index {index}. Missing={missing}, unknown={unknown}."
            )

        category = finding["category"]
        severity = finding["severity"]
        action = finding["action"]
        description = finding["description"]
        finding_evidence_ids = _validate_string_list(
            f"findings[{index}].evidence_ids", finding["evidence_ids"]
        )

        if category not in REVIEW_CATEGORIES:
            raise ReviewerAgentError(f"Invalid finding category: {category!r}.")
        if severity not in REVIEW_SEVERITIES:
            raise ReviewerAgentError(f"Invalid finding severity: {severity!r}.")
        if action not in REVIEW_ACTIONS:
            raise ReviewerAgentError(f"Invalid finding action: {action!r}.")
        if not isinstance(description, str) or not description.strip():
            raise ReviewerAgentError(f"findings[{index}].description must be non-empty.")

        unknown_evidence = set(finding_evidence_ids) - evidence_ids
        if unknown_evidence:
            raise ReviewerAgentError(
                f"findings[{index}] references unavailable evidence ids: {sorted(unknown_evidence)}."
            )

        validated.append(
            {
                "category": category,
                "severity": severity,
                "description": description.strip(),
                "evidence_ids": finding_evidence_ids,
                "action": action,
            }
        )
    return validated


def _validate_review(review: Any, evidence: list[dict[str, Any]]) -> dict[str, Any]:
    if not isinstance(review, dict):
        raise ReviewerAgentError("Reviewer response must be a JSON object.")
    missing = REVIEW_KEYS - set(review)
    unknown = set(review) - REVIEW_KEYS
    if missing or unknown:
        raise ReviewerAgentError(f"Invalid reviewer response keys. Missing={missing}, unknown={unknown}.")

    verdict = review["verdict"]
    if verdict not in REVIEW_VERDICTS:
        raise ReviewerAgentError(f"Invalid reviewer verdict: {verdict!r}.")
    if not isinstance(review["summary"], str) or not review["summary"].strip():
        raise ReviewerAgentError("summary must be a non-empty string.")

    evidence_ids = {item["evidence_id"] for item in evidence}
    findings = _validate_findings(review["findings"], evidence_ids)
    approved_result_ids = _validate_string_list("approved_result_ids", review["approved_result_ids"])

    has_blocking = any(finding["severity"] == "blocking" for finding in findings)
    if verdict == "accept" and has_blocking:
        raise ReviewerAgentError("accept verdict must not contain blocking findings.")
    if verdict in {"revise", "blocked"} and not has_blocking:
        raise ReviewerAgentError(f"{verdict} verdict requires at least one blocking finding.")
    if verdict == "accept" and any(finding["action"] != "accept" for finding in findings):
        raise ReviewerAgentError("accept verdict findings must use action=accept.")

    return {
        "verdict": verdict,
        "findings": findings,
        "approved_result_ids": approved_result_ids,
        "summary": review["summary"].strip(),
    }


def _basic_blocked_review(question: str, reason: str) -> dict[str, Any]:
    return {
        "verdict": "blocked",
        "findings": [
            {
                "category": "missing_evidence",
                "severity": "blocking",
                "description": reason,
                "evidence_ids": [],
                "action": "query_more",
            }
        ],
        "approved_result_ids": [],
        "summary": f"Chưa đủ căn cứ để duyệt kết quả cho câu hỏi: {question}",
    }


def review_financial_answer(
    question: str,
    answer: dict[str, Any],
    evidence: list[dict[str, Any]],
    *,
    tool_trace: dict[str, Any] | None = None,
    prior_findings: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Review one answer/calculation using only caller-supplied context.

    The caller owns database access, memory lookup, graph routing, and persistence.
    Evidence objects require ``evidence_id``; ``raw_text``/``text`` is optional but
    strongly recommended for real reviews.
    """

    if not isinstance(question, str) or not question.strip():
        raise ReviewerAgentError("question must be a non-empty string.")
    if not isinstance(answer, dict):
        raise ReviewerAgentError("answer must be an object.")
    if prior_findings is not None and not isinstance(prior_findings, list):
        raise ReviewerAgentError("prior_findings must be a list when supplied.")

    question = question.strip()
    normalized_evidence = _normalize_evidence(evidence)
    if not normalized_evidence:
        return _basic_blocked_review(question, "Không có evidence để reviewer kiểm tra.")

    load_dotenv()
    try:
        raw_review = chat_json(
            agent="reviewer",
            messages=_build_messages(
                question,
                answer,
                normalized_evidence,
                tool_trace=_normalize_optional_mapping("tool_trace", tool_trace),
                prior_findings=prior_findings or [],
            ),
            max_tokens=700,
            title="Financial report reviewer agent",
        )
    except LLMClientError as error:
        raise ReviewerAgentError(str(error)) from error

    return _validate_review(raw_review, normalized_evidence)
