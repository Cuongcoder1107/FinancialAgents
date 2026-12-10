"""Neo4j access for the Retrieval agent (one shared driver, small result cache)."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

from langgraph_agents.retrieval.errors import RetrievalError
from langgraph_agents.shared.config import neo4j_config

LOGGER = logging.getLogger(__name__)

ENTITY_CHUNKS_QUERY = """
MATCH (d:Document)
WHERE ($company_code IS NULL OR d.stock_symbol = $company_code)
  AND ($company_name IS NULL OR d.company_name = $company_name)
  AND ($report_year IS NULL OR d.report_year = $report_year)
  AND ($reporting_period IS NULL OR d.reporting_period = $reporting_period)
  AND ($report_type IS NULL OR d.report_type = $report_type)
MATCH (d)-[:HAS_SECTION]->(section:Section)
CALL (section) {
  MATCH (section)-[:HAS_CHUNK]->(chunk:Chunk)
  RETURN chunk, null AS subsection_title
  UNION
  MATCH (section)-[:HAS_SUBSECTION]->(subsection:Subsection)-[:HAS_CHUNK]->(chunk:Chunk)
  RETURN chunk, subsection.title AS subsection_title
}
WITH d, section, chunk, subsection_title
WHERE ($required_chunk_type IS NULL OR chunk.type = $required_chunk_type)
RETURN DISTINCT
  d.document_id AS document_id,
  d.source AS source,
  d.stock_symbol AS company_code,
  d.company_name AS company_name,
  d.report_year AS report_year,
  d.reporting_period AS reporting_period,
  d.report_type AS report_type,
  section.title AS section_title,
  subsection_title,
  chunk.node_id AS chunk_id,
  chunk.type AS chunk_type,
  chunk.text AS text,
  chunk.table_description AS table_description,
  chunk.table_unit AS table_unit,
  chunk.table_rows_json AS table_rows_json,
  chunk.table_header_json AS table_header_json,
  chunk.page_start AS page_start,
  chunk.page_end AS page_end,
  chunk.embedding AS embedding
"""


@lru_cache(maxsize=1)
def get_driver() -> tuple[Any, str]:
    try:
        from neo4j import GraphDatabase
    except ImportError as error:
        raise RetrievalError("Missing dependency: pip install neo4j") from error

    uri, username, password, database = neo4j_config()
    if not password or password == "your-neo4j-password":
        raise RetrievalError("Set NEO4J_PASSWORD in the project .env first.")
    driver = GraphDatabase.driver(uri, auth=(username, password))
    try:
        driver.verify_connectivity()
    except Exception as error:
        driver.close()
        raise RetrievalError(f"Neo4j connection failed: {error}") from error
    return driver, database


def close_driver() -> None:
    if get_driver.cache_info().currsize:
        get_driver()[0].close()
        get_driver.cache_clear()
    _cached_chunks.cache_clear()


@lru_cache(maxsize=8)
def _cached_chunks(
    company_code: str | None,
    company_name: str | None,
    report_year: int | None,
    reporting_period: str | None,
    report_type: str | None,
    required_chunk_type: str | None,
) -> tuple[dict[str, Any], ...]:
    driver, database = get_driver()
    params = {
        "company_code": company_code,
        "company_name": company_name,
        "report_year": report_year,
        "reporting_period": reporting_period,
        "report_type": report_type,
        "required_chunk_type": required_chunk_type,
    }
    try:
        with driver.session(database=database) as session:
            return tuple(record.data() for record in session.run(ENTITY_CHUNKS_QUERY, **params))
    except Exception as error:
        LOGGER.exception("[retrieval] Neo4j chunk query failed")
        raise RetrievalError(f"Neo4j chunk query failed: {error}") from error


def query_entity_chunks(
    *,
    company_code: str | None,
    company_name: str | None,
    report_year: int | None,
    reporting_period: str | None,
    report_type: str | None,
    required_chunk_type: str | None,
) -> list[dict[str, Any]]:
    """Return candidate chunks filtered by entity metadata (results are cached per filter set)."""

    return list(
        _cached_chunks(
            company_code, company_name, report_year, reporting_period, report_type, required_chunk_type
        )
    )


def query_chunk_text(evidence_id: str) -> str | None:
    """Read the extracted content of a single evidence chunk."""

    driver, database = get_driver()
    try:
        with driver.session(database=database) as session:
            record = session.run(
                "MATCH (chunk:Chunk {node_id: $evidence_id}) "
                "RETURN chunk.text AS text LIMIT 1",
                evidence_id=evidence_id,
            ).single()
    except Exception as error:
        raise RetrievalError("Không thể đọc nội dung nguồn từ Neo4j.") from error
    return record["text"] if record is not None else None
