"""Neo4j-backed report chunk retrieval tools."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from pipeline.build_graph.build_neo4j_graph import neo4j_config


LOGGER = logging.getLogger(__name__)


class RetrievalError(RuntimeError):
    """Raised when retrieval cannot connect to or query Neo4j."""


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
  chunk.source_chunk_id AS source_chunk_id,
  chunk.type AS chunk_type,
  chunk.text AS text,
  chunk.table_description AS table_description,
  chunk.table_unit AS table_unit,
  chunk.page_start AS page_start,
  chunk.page_end AS page_end,
  chunk.embedding AS embedding
"""


DOCUMENT_OUTLINE_QUERY = """
MATCH (d:Document)
WHERE ($company_code IS NULL OR d.stock_symbol = $company_code)
  AND ($company_name IS NULL OR d.company_name = $company_name)
  AND ($report_year IS NULL OR d.report_year = $report_year)
  AND ($reporting_period IS NULL OR d.reporting_period = $reporting_period)
  AND ($report_type IS NULL OR d.report_type = $report_type)
MATCH (d)-[section_rel:HAS_SECTION]->(section:Section)
CALL (section) {
  MATCH (section)-[chunk_rel:HAS_CHUNK]->(chunk:Chunk)
  RETURN chunk, null AS subsection_title, chunk_rel.position AS chunk_position
  UNION
  MATCH (section)-[:HAS_SUBSECTION]->(subsection:Subsection)-[chunk_rel:HAS_CHUNK]->(chunk:Chunk)
  RETURN chunk, subsection.title AS subsection_title, chunk_rel.position AS chunk_position
}
RETURN
  d.document_id AS document_id,
  d.source AS source,
  d.stock_symbol AS company_code,
  d.company_name AS company_name,
  d.report_year AS report_year,
  d.reporting_period AS reporting_period,
  d.report_type AS report_type,
  section.node_id AS section_id,
  section.source_section_id AS source_section_id,
  section.title AS section_title,
  section_rel.position AS section_position,
  chunk.node_id AS chunk_id,
  chunk.source_chunk_id AS source_chunk_id,
  chunk.type AS chunk_type,
  chunk.table_description AS table_description,
  chunk_position
ORDER BY section_position, chunk_position
"""

DOCUMENT_TABLE_OUTLINE_QUERY = DOCUMENT_OUTLINE_QUERY


ENTITY_CHUNKS_BY_SOURCE_IDS_QUERY = """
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
WHERE chunk.source_chunk_id IN $source_chunk_ids OR chunk.node_id IN $source_chunk_ids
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
  chunk.source_chunk_id AS source_chunk_id,
  chunk.type AS chunk_type,
  chunk.text AS text,
  chunk.table_description AS table_description,
  chunk.table_unit AS table_unit,
  chunk.page_start AS page_start,
  chunk.page_end AS page_end,
  chunk.embedding AS embedding
"""


def record_data(record: Any) -> dict[str, Any]:
    if hasattr(record, "data"):
        return record.data()
    return dict(record)


def query_entity_chunks(
    driver: Any,
    database: str,
    entity: dict[str, Any],
) -> list[dict[str, Any]]:
    """Apply entity metadata filters before returning its text/table chunks."""

    params = {
        "company_code": entity["company_code"],
        "company_name": entity["company_name"],
        "report_year": entity["report_year"],
        "reporting_period": entity["reporting_period"],
        "report_type": entity["report_type"],
        "required_chunk_type": entity.get("required_chunk_type")
        or ("table" if entity.get("need_calculate") else None),
    }
    try:
        with driver.session(database=database) as session:
            records = session.run(ENTITY_CHUNKS_QUERY, **params)
            rows = [record_data(record) for record in records]
    except Exception as error:
        LOGGER.exception("[retrieval] Neo4j chunk query failed")
        raise RetrievalError(f"Neo4j chunk query failed: {error}") from error

    if entity.get("required_chunk_type") == "table" or entity.get("need_calculate"):
        rows = [row for row in rows if row.get("chunk_type") == "table"]
    return rows


def _entity_metadata_params(entity: dict[str, Any]) -> dict[str, Any]:
    return {
        "company_code": entity["company_code"],
        "company_name": entity["company_name"],
        "report_year": entity["report_year"],
        "reporting_period": entity["reporting_period"],
        "report_type": entity["report_type"],
    }


def query_document_outline(
    driver: Any,
    database: str,
    entity: dict[str, Any],
) -> dict[str, Any]:
    """Return a compact section/table outline for the metadata-matched document."""

    try:
        with driver.session(database=database) as session:
            records = session.run(DOCUMENT_OUTLINE_QUERY, **_entity_metadata_params(entity))
            rows = [record_data(record) for record in records]
    except Exception as error:
        LOGGER.exception("[retrieval] Neo4j outline query failed")
        raise RetrievalError(f"Neo4j outline query failed: {error}") from error

    document: dict[str, Any] | None = None
    sections: dict[str, dict[str, Any]] = {}
    seen_tables: set[tuple[str, str]] = set()
    for row in rows:
        if document is None and row.get("document_id"):
            document = {
                "document_id": row.get("document_id"),
                "source": row.get("source"),
                "company_code": row.get("company_code"),
                "company_name": row.get("company_name"),
                "report_year": row.get("report_year"),
                "reporting_period": row.get("reporting_period"),
                "report_type": row.get("report_type"),
            }
        section_id = row.get("source_section_id") or row.get("section_id")
        if not section_id:
            continue
        section = sections.setdefault(
            str(section_id),
            {
                "id": section_id,
                "title": row.get("section_title"),
                "tables": [],
                "_position": row.get("section_position") or 0,
            },
        )
        if row.get("chunk_type") != "table":
            continue
        source_chunk_id = row.get("source_chunk_id")
        chunk_id = row.get("chunk_id")
        outline_id = source_chunk_id or chunk_id
        if not outline_id:
            continue
        seen_key = (str(section_id), str(outline_id))
        if seen_key in seen_tables:
            continue
        seen_tables.add(seen_key)
        table = {
            "id": outline_id,
            "table_description": row.get("table_description"),
            "type": "table",
        }
        section["tables"].append({key: value for key, value in table.items() if value is not None})

    ordered_sections = sorted(sections.values(), key=lambda section: section.get("_position") or 0)
    for section in ordered_sections:
        section.pop("_position", None)
    return {"document": document or {}, "sections": ordered_sections}


def query_document_table_outline(
    driver: Any,
    database: str,
    entity: dict[str, Any],
) -> dict[str, Any]:
    """Backward-compatible alias for :func:`query_document_outline`."""

    return query_document_outline(driver, database, entity)


def query_entity_chunks_by_source_ids(
    driver: Any,
    database: str,
    entity: dict[str, Any],
    source_chunk_ids: list[str],
) -> list[dict[str, Any]]:
    """Load full chunks for selected parser chunk ids after metadata filtering."""

    if not source_chunk_ids:
        return []
    params = {
        **_entity_metadata_params(entity),
        "source_chunk_ids": source_chunk_ids,
    }
    try:
        with driver.session(database=database) as session:
            records = session.run(ENTITY_CHUNKS_BY_SOURCE_IDS_QUERY, **params)
            return [record_data(record) for record in records]
    except Exception as error:
        LOGGER.exception("[retrieval] Neo4j selected chunk query failed")
        raise RetrievalError(f"Neo4j selected chunk query failed: {error}") from error


def connect_neo4j() -> tuple[Any, str]:
    """Create and verify a Neo4j driver using the project .env configuration."""

    try:
        from neo4j import GraphDatabase
    except ImportError as error:
        raise RetrievalError("Missing dependency: python -m pip install neo4j") from error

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
