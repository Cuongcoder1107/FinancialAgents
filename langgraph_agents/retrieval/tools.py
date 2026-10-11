"""LangChain tools owned by the Retrieval agent."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool

from langgraph_agents.retrieval.embedding import create_embeddings
from langgraph_agents.retrieval.neo4j_store import query_entity_chunks


@tool
def embed_queries(texts: list[str]) -> list[list[float]]:
    """Embed search queries into vectors (one vector per input text)."""

    return create_embeddings(texts)


@tool
def fetch_entity_chunks(
    company_code: str | None = None,
    company_name: str | None = None,
    report_year: int | None = None,
    reporting_period: str | None = None,
    report_type: str | None = None,
    required_chunk_type: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch candidate report chunks (with embeddings) for one entity, filtered by report metadata.

    required_chunk_type is "table", "text" or null for any chunk type.
    """

    return query_entity_chunks(
        company_code=company_code,
        company_name=company_name,
        report_year=report_year,
        reporting_period=reporting_period,
        report_type=report_type,
        required_chunk_type=required_chunk_type,
    )
