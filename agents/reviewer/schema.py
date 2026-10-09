"""Input/output contract for the reviewer agent."""

REVIEW_KEYS = {"verdict", "findings", "approved_result_ids", "summary"}
FINDING_KEYS = {"category", "severity", "description", "evidence_ids", "action"}

REVIEW_CATEGORIES = {
    "missing_evidence",
    "wrong_scope",
    "conflicting_source",
    "wrong_formula",
    "wrong_tool",
    "wrong_argument",
    "unit_mismatch",
    "arithmetic_mismatch",
    "unsupported_claim",
}

REVIEW_ACTIONS = {"query_more", "rerun_solving", "clarify_user", "accept"}
REVIEW_SEVERITIES = {"blocking", "warning"}
REVIEW_VERDICTS = {"accept", "revise", "blocked"}

__all__ = [
    "FINDING_KEYS",
    "REVIEW_ACTIONS",
    "REVIEW_CATEGORIES",
    "REVIEW_KEYS",
    "REVIEW_SEVERITIES",
    "REVIEW_VERDICTS",
]
