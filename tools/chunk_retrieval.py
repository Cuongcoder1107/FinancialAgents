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
