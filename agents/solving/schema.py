"""Input/output contract for the financial solving agent."""

PLAN_KEYS = {
    "status",
    "metric",
    "formula",
    "tool_name",
    "arguments",
    "citations",
    "missing_fields",
    "explanation",
}
CITATION_KEYS = {"argument_name", "evidence_id", "quote"}
SOLVING_PLAN_STATUSES = {"ready", "needs_data", "unsupported"}
SOLVING_OUTPUT_STATUSES = {"calculated", "needs_data", "unsupported", "error"}
NON_EVIDENCE_ARGUMENTS = {"days_in_period"}

__all__ = [
    "CITATION_KEYS",
    "NON_EVIDENCE_ARGUMENTS",
    "PLAN_KEYS",
    "SOLVING_OUTPUT_STATUSES",
    "SOLVING_PLAN_STATUSES",
]
