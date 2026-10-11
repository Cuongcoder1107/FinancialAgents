"""Input/output contract for the query expansion agent."""

from langgraph_agents.shared.schema import VALID_PERIODS, VALID_REPORT_TYPES

QUERY_REQUIRED_KEYS = {"intent", "entities", "direct_response"}
QUERY_OPTIONAL_KEYS = {"entity_plans"}
ENTITY_SCOPE_REQUIRED_KEYS = {
    "company_code",
    "company_name",
    "report_year",
    "reporting_period",
    "report_type",
}
QUERY_ENTITY_REQUIRED_KEYS = {
    "company_code",
    "company_name",
    "report_year",
    "reporting_period",
    "report_type",
    "key",
    "need_calculate",
}
QUERY_KEY_REQUIRED_KEYS = {"semantic_query", "keywords"}
VALID_QUERY_INTENTS = {"search", "calculate", "other"}

__all__ = [
    "ENTITY_SCOPE_REQUIRED_KEYS",
    "QUERY_OPTIONAL_KEYS",
    "QUERY_ENTITY_REQUIRED_KEYS",
    "QUERY_KEY_REQUIRED_KEYS",
    "QUERY_REQUIRED_KEYS",
    "VALID_PERIODS",
    "VALID_QUERY_INTENTS",
    "VALID_REPORT_TYPES",
]
