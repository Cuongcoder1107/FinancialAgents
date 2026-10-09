"""Input/output contract for the retrieval agent."""

from agents.expansion.schema import (
    QUERY_ENTITY_REQUIRED_KEYS,
    QUERY_KEY_REQUIRED_KEYS,
    QUERY_REQUIRED_KEYS,
    VALID_QUERY_INTENTS,
)
from agents.shared.schema import VALID_PERIODS, VALID_REPORT_TYPES

RETRIEVAL_RESULT_KEYS = {"intent", "direct_response", "results"}
ENTITY_RETRIEVAL_INPUT_KEYS = {"question", "entity_index", "entity", "entity_plan"}
ENTITY_RETRIEVAL_OUTPUT_KEYS = {
    "entity_index",
    "intent",
    "status",
    "entity",
    "evidence_groups",
    "missing_operands",
    "debug",
}
RETRIEVAL_GROUP_KEYS = {"entity", "chunks", "entity_index", "evidence_groups", "missing_operands"}
RETRIEVAL_EVIDENCE_GROUP_KEYS = {
    "purpose",
    "operand_name",
    "query",
    "chunks",
}
RETRIEVAL_CHUNK_KEYS = {
    "document_id",
    "source",
    "company_code",
    "company_name",
    "report_year",
    "reporting_period",
    "report_type",
    "chunk_id",
    "type",
    "text",
    "table_description",
    "table_unit",
    "section_title",
    "subsection_title",
    "page_start",
    "page_end",
    "vector_score",
    "vector_rank",
    "keyword_score",
    "keyword_rank",
    "rrf_score",
}

__all__ = [
    "QUERY_ENTITY_REQUIRED_KEYS",
    "QUERY_KEY_REQUIRED_KEYS",
    "QUERY_REQUIRED_KEYS",
    "ENTITY_RETRIEVAL_INPUT_KEYS",
    "ENTITY_RETRIEVAL_OUTPUT_KEYS",
    "RETRIEVAL_CHUNK_KEYS",
    "RETRIEVAL_EVIDENCE_GROUP_KEYS",
    "RETRIEVAL_GROUP_KEYS",
    "RETRIEVAL_RESULT_KEYS",
    "VALID_PERIODS",
    "VALID_QUERY_INTENTS",
    "VALID_REPORT_TYPES",
]
