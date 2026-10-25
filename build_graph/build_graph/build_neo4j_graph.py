"""Build a Neo4j graph from the parser JSON output."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any


LOGGER = logging.getLogger(__name__)
TEST_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TEST_DIR))

from build_graph.common.schema import normalize_report_type, normalize_reporting_period


def parser_json_paths() -> list[Path]:
    """Return every metadata-named parser result under build_graph/parsing."""

    candidates = sorted(
        path
        for path in (TEST_DIR / "build_graph" / "parsing").rglob("*.json")
        if path.name != "structured_report.json"
    )
    if not candidates:
        raise FileNotFoundError(
            "No metadata-named parser result found in build_graph/parsing. Run the parser first."
        )
    return candidates


def load_dotenv(path: str = ".env") -> None:
    """Load simple KEY=VALUE entries without requiring python-dotenv."""

    dotenv_path = TEST_DIR / path
    if not dotenv_path.exists():
        return

    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        os.environ.setdefault(name.strip(), value.strip().strip("\"'"))


def neo4j_config() -> tuple[str, str, str, str]:
    load_dotenv()
    return (
        os.getenv("NEO4J_URI", "bolt://localhost:7687").strip(),
        os.getenv("NEO4J_USERNAME", "neo4j").strip(),
        os.getenv("NEO4J_PASSWORD", "").strip(),
        os.getenv("NEO4J_DATABASE", "neo4j").strip(),
    )


def read_parser_result(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as input_file:
        result = json.load(input_file)
    if not isinstance(result.get("sections"), list):
        raise ValueError("The parser JSON must contain a 'sections' list.")
    metadata = result.get("metadata")
    if isinstance(metadata, dict):
        metadata["report_type"] = normalize_report_type(metadata.get("report_type"))
        metadata["reporting_period"] = normalize_reporting_period(metadata.get("reporting_period"))
    return result

CHUNK_OPTIONAL_FIELDS = (
    "statement", "note_no", "note_title", "note_group", "table_title", "statement_part", "statement_parts",
)


def _chunk_fields(chunk: dict[str, Any]) -> dict[str, Any]:
    """Chunk fields for Neo4j; structured table data is stored as JSON strings."""

    fields = {key: value for key, value in chunk.items() if key not in ("table_rows", "table_header")}
    for key in CHUNK_OPTIONAL_FIELDS:
        fields.setdefault(key, None)
    rows = chunk.get("table_rows")
    header = chunk.get("table_header")
    fields["table_rows_json"] = json.dumps(rows, ensure_ascii=False) if rows else None
    fields["table_header_json"] = json.dumps(header, ensure_ascii=False) if header else None
    return fields


def chunks_for_scope(scope: dict[str, Any]) -> list[dict[str, Any]]:
    return [chunk for chunk in scope.get("chunks", []) if isinstance(chunk, dict)]


def _chunk_number(chunk_id: str) -> str:
    return chunk_id.rsplit("-", 1)[-1] if "-" in chunk_id else chunk_id


def _section_number(section_id: str) -> str:
    return section_id.rsplit("-", 1)[-1] if "-" in section_id else section_id


def _subsection_numbers(subsection_id: str) -> tuple[str, str]:
    parts = subsection_id.split("-")
    if len(parts) >= 4 and parts[0] == "section" and parts[2] == "subsection":
        return parts[1], parts[3]
    return "unknown", subsection_id


def _metadata_key(metadata: dict[str, Any], *field_names: str) -> str:
    return "_".join(
        str(metadata.get(field_name) or "unknown").strip()
        for field_name in field_names
    )


def _document_identity_key(metadata: dict[str, Any]) -> str:
    return _metadata_key(
        metadata,
        "stock_symbol",
        "company_name",
        "report_year",
        "reporting_period",
        "report_type",
    )


def _stable_document_id(metadata: dict[str, Any]) -> str:
    raw_key = _document_identity_key(metadata)
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def _stable_section_id(metadata: dict[str, Any], section_id: str) -> str:
    raw_key = (
        f"{_document_identity_key(metadata)}"
        f"_{_section_number(section_id)}"
    )
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def _stable_subsection_id(metadata: dict[str, Any], subsection_id: str) -> str:
    section_number, subsection_number = _subsection_numbers(subsection_id)
    raw_key = (
        f"{_document_identity_key(metadata)}"
        f"_{section_number}_{subsection_number}"
    )
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def _stable_chunk_id(metadata: dict[str, Any], chunk_id: str) -> str:
    raw_key = (
        f"{_document_identity_key(metadata)}"
        f"_{_chunk_number(chunk_id)}"
    )
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def _embedding_dimensions(chunk_rows: list[dict[str, Any]]) -> int | None:
    for row in chunk_rows:
        embedding = row.get("embedding")
        if isinstance(embedding, list) and embedding:
            return len(embedding)
    return None


def build_graph(driver: Any, database: str, document: dict[str, Any]) -> dict[str, int]:
    sections = document["sections"]
    metadata = document.get("metadata", {})
    source_document_id = Path(document.get("source", "financial-report")).stem
    document_id = _stable_document_id(metadata)
    document_props = {
        "document_id": document_id,
        "source_document_id": source_document_id,
        "source": document.get("source", ""),
        "encoding": document.get("encoding", "utf-8"),
        "schema": document.get("schema", ""),
        **metadata,
    }

    with driver.session(database=database) as session:
        session.run(
            """
            MERGE (d:Document {document_id: $document_id})
            SET d.source_document_id = $source_document_id,
                d.source = $source, d.encoding = $encoding, d.schema = $schema,
                d.section_count = $section_count,
                d.report_type = $report_type,
                d.reporting_period = $reporting_period,
                d.report_year = $report_year,
                d.company_name = $company_name,
                d.stock_symbol = $stock_symbol
            """,
            **document_props,
            section_count=len(sections),
        ).consume()

        if document_props.get("stock_symbol"):
            session.run(
                """
                MATCH (d:Document {document_id: $document_id})
                MERGE (c:Company {stock_symbol: $stock_symbol})
                SET c.company_name = coalesce(c.company_name, $company_name),
                    c.stock_symbol = $stock_symbol
                MERGE (c)-[:HAS_DOCUMENT]->(d)
                """,
                **document_props,
            ).consume()

        if document_props.get("report_year") is not None:
            session.run(
                """
                MATCH (d:Document {document_id: $document_id})
                MERGE (y:Year {value: $report_year})
                MERGE (d)-[:IN_YEAR]->(y)
                """,
                **document_props,
            ).consume()

        if document_props.get("reporting_period"):
            session.run(
                """
                MATCH (d:Document {document_id: $document_id})
                MERGE (p:Period {value: $reporting_period})
                MERGE (d)-[:IN_PERIOD]->(p)
                """,
                **document_props,
            ).consume()

        if document_props.get("report_type"):
            session.run(
                """
                MATCH (d:Document {document_id: $document_id})
                MERGE (rt:ReportType {value: $report_type})
                MERGE (d)-[:HAS_REPORT_TYPE]->(rt)
                """,
                **document_props,
            ).consume()

        section_rows: list[dict[str, Any]] = []
        subsection_rows: list[dict[str, Any]] = []
        chunk_rows: list[dict[str, Any]] = []
        section_chunk_rows: list[dict[str, Any]] = []
        subsection_chunk_rows: list[dict[str, Any]] = []

        for section_position, section in enumerate(sections, start=1):
            section_key = _stable_section_id(metadata, section["id"])
            section_rows.append(
                {
                    "document_id": document_id,
                    "section_key": section_key,
                    "section_id": section_key,
                    "source_section_id": section["id"],
                    "section_number": _section_number(section["id"]),
                    "title": section.get("title", ""),
                    "heading": section.get("heading", ""),
                    "page_start": section.get("page_start"),
                    "page_end": section.get("page_end"),
                    "statement": section.get("statement"),
                    "position": section_position,
                }
            )

            previous_chunk_key: str | None = None
            for chunk_position, chunk in enumerate(chunks_for_scope(section), start=1):
                chunk_id = _stable_chunk_id(metadata, chunk["id"])
                chunk_rows.append(
                    {
                        "document_id": document_id,
                        "chunk_key": chunk_id,
                        "chunk_id": chunk_id,
                        "source_chunk_id": chunk["id"],
                        "chunk_number": _chunk_number(chunk["id"]),
                        **_chunk_fields(chunk),
                    }
                )
                section_chunk_rows.append(
                    {
                        "document_id": document_id,
                        "section_key": section_key,
                        "chunk_key": chunk_id,
                        "position": chunk_position,
                    }
                )
                if previous_chunk_key is not None:
                    section_chunk_rows.append(
                        {
                            "document_id": document_id,
                            "section_key": section_key,
                            "chunk_key": chunk_id,
                            "previous_chunk_key": previous_chunk_key,
                            "position": chunk_position,
                        }
                    )
                previous_chunk_key = chunk_id

            for subsection_position, subsection in enumerate(
                section.get("subsections", []), start=1
            ):
                subsection_key = _stable_subsection_id(metadata, subsection["id"])
                section_number, subsection_number = _subsection_numbers(subsection["id"])
                subsection_rows.append(
                    {
                        "section_key": section_key,
                        "subsection_key": subsection_key,
                        "subsection_id": subsection_key,
                        "source_subsection_id": subsection["id"],
                        "section_number": section_number,
                        "subsection_number": subsection_number,
                        "title": subsection.get("title", ""),
                        "heading": subsection.get("heading", ""),
                        "page_start": subsection.get("page_start"),
                        "page_end": subsection.get("page_end"),
                        "statement": subsection.get("statement"),
                        "note_no": subsection.get("note_no"),
                        "note_group": subsection.get("note_group"),
                        "position": subsection_position,
                    }
                )

                previous_chunk_key = None
                for chunk_position, chunk in enumerate(chunks_for_scope(subsection), start=1):
                    chunk_id = _stable_chunk_id(metadata, chunk["id"])
                    chunk_rows.append(
                        {
                            "document_id": document_id,
                            "chunk_key": chunk_id,
                            "chunk_id": chunk_id,
                            "source_chunk_id": chunk["id"],
                            "chunk_number": _chunk_number(chunk["id"]),
                            **_chunk_fields(chunk),
                        }
                    )
                    subsection_chunk_rows.append(
                        {
                            "subsection_key": subsection_key,
                            "chunk_key": chunk_id,
                            "position": chunk_position,
                        }
                    )
                    if previous_chunk_key is not None:
                        subsection_chunk_rows.append(
                            {
                                "subsection_key": subsection_key,
                                "chunk_key": chunk_id,
                                "previous_chunk_key": previous_chunk_key,
                                "position": chunk_position,
                            }
                        )
                    previous_chunk_key = chunk_id

        session.run(
            """
            UNWIND $rows AS row
            MATCH (d:Document {document_id: row.document_id})
            MERGE (s:Section {node_id: row.section_key})
            SET s.document_id = row.document_id, s.section_id = row.section_id,
                s.source_section_id = row.source_section_id,
                s.section_number = row.section_number,
                s.title = row.title, s.heading = row.heading,
                s.page_start = row.page_start, s.page_end = row.page_end,
                s.statement = row.statement,
                s.position = row.position
            MERGE (d)-[r:HAS_SECTION]->(s)
            SET r.position = row.position
            """,
            rows=section_rows,
        ).consume()

        session.run(
            """
            UNWIND $rows AS row
            MATCH (s:Section {node_id: row.section_key})
            MERGE (ss:Subsection {node_id: row.subsection_key})
            SET ss.document_id = s.document_id, ss.subsection_id = row.subsection_id,
                ss.source_subsection_id = row.source_subsection_id,
                ss.section_number = row.section_number,
                ss.subsection_number = row.subsection_number,
                ss.title = row.title, ss.heading = row.heading,
                ss.page_start = row.page_start, ss.page_end = row.page_end,
                ss.statement = row.statement, ss.note_no = row.note_no,
                ss.note_group = row.note_group,
                ss.position = row.position
            MERGE (s)-[r:HAS_SUBSECTION]->(ss)
            SET r.position = row.position
            """,
            rows=subsection_rows,
        ).consume()

        session.run(
            """
            UNWIND $rows AS row
            MERGE (c:Chunk {node_id: row.chunk_key})
            SET c.document_id = row.document_id, c.chunk_id = row.chunk_id,
                c.source_chunk_id = row.source_chunk_id,
                c.chunk_number = row.chunk_number,
                c.type = row.type, c.text = row.text,
                c.page_start = row.page_start, c.page_end = row.page_end,
                c.document_id = row.document_id,
                c.embedding = row.embedding,
                c.embedding_model = row.embedding_model,
                c.embedding_dimensions = row.embedding_dimensions,
                c.embedding_text_hash = row.embedding_text_hash,
                c.embedding_source = row.embedding_source,
                c.embedding_updated_at = row.embedding_updated_at,
                c.table_description = row.table_description,
                c.table_unit = row.table_unit,
                c.table_description_model = row.table_description_model,
                c.table_description_source_hash = row.table_description_source_hash,
                c.table_description_updated_at = row.table_description_updated_at,
                c.statement = row.statement, c.note_no = row.note_no,
                c.note_title = row.note_title, c.note_group = row.note_group,
                c.table_title = row.table_title, c.statement_part = row.statement_part,
                c.statement_parts = row.statement_parts,
                c.table_rows_json = row.table_rows_json,
                c.table_header_json = row.table_header_json
            """,
            rows=chunk_rows,
        ).consume()

        embedding_dimensions = _embedding_dimensions(chunk_rows)
        if embedding_dimensions:
            session.run(
                f"""
                CREATE VECTOR INDEX chunk_embedding_index IF NOT EXISTS
                FOR (c:Chunk) ON (c.embedding)
                OPTIONS {{
                  indexConfig: {{
                    `vector.dimensions`: {embedding_dimensions},
                    `vector.similarity_function`: 'cosine'
                  }}
                }}
                """
            ).consume()

        session.run(
            """
            UNWIND $rows AS row
            MATCH (s:Section {node_id: row.section_key})
            MATCH (c:Chunk {node_id: row.chunk_key})
            MERGE (s)-[r:HAS_CHUNK]->(c)
            SET r.position = row.position
            """,
            rows=[row for row in section_chunk_rows if "previous_chunk_key" not in row],
        ).consume()

        session.run(
            """
            UNWIND $rows AS row
            MATCH (ss:Subsection {node_id: row.subsection_key})
            MATCH (c:Chunk {node_id: row.chunk_key})
            MERGE (ss)-[r:HAS_CHUNK]->(c)
            SET r.position = row.position
            """,
            rows=subsection_chunk_rows,
        ).consume()

        next_rows = [
            row
            for row in section_chunk_rows + subsection_chunk_rows
            if "previous_chunk_key" in row
        ]
        session.run(
            """
            UNWIND $rows AS row
            MATCH (previous:Chunk {node_id: row.previous_chunk_key})
            MATCH (current:Chunk {node_id: row.chunk_key})
            MERGE (previous)-[:NEXT]->(current)
            """,
            rows=next_rows,
        ).consume()

        counts = session.run(
            """
            MATCH (d:Document {document_id: $document_id})
            OPTIONAL MATCH (d)-[:HAS_SECTION]->(s:Section)
            OPTIONAL MATCH (s)-[:HAS_SUBSECTION]->(ss:Subsection)
            OPTIONAL MATCH (c:Chunk {document_id: $document_id})
            RETURN count(DISTINCT s) AS sections,
                   count(DISTINCT ss) AS subsections,
                   count(DISTINCT c) AS chunks
            """,
            document_id=document_id,
        ).single()

    return {
        "sections": counts["sections"],
        "subsections": counts["subsections"],
        "chunks": counts["chunks"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, help="Parser JSON output path")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete every node and relationship before importing",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    try:
        from neo4j import GraphDatabase
    except ImportError:
        print("Missing dependency: python -m pip install neo4j", file=sys.stderr)
        return 2

    try:
        input_paths = [args.input] if args.input else parser_json_paths()
        LOGGER.info("Found %d parser JSON file(s)", len(input_paths))
        uri, username, password, database = neo4j_config()
        if not password or password == "your-neo4j-password":
            print("Set NEO4J_PASSWORD in the project-root .env first.", file=sys.stderr)
            return 2

        driver = GraphDatabase.driver(uri, auth=(username, password))
        try:
            driver.verify_connectivity()
            if args.reset:
                LOGGER.warning("Resetting the complete Neo4j database graph")
                with driver.session(database=database) as session:
                    session.run("MATCH (n) DETACH DELETE n").consume()

            all_counts = []
            for input_path in input_paths:
                LOGGER.info("Importing parser result: %s", input_path)
                document = read_parser_result(input_path)
                all_counts.append((input_path, build_graph(driver, database, document)))
        finally:
            driver.close()

        print(f"Graph import OK: {uri}, database={database}")
        for input_path, counts in all_counts:
            print(f"{input_path}: {counts['sections']} sections, "
                  f"{counts['subsections']} subsections, {counts['chunks']} chunks")
        return 0
    except Exception as error:
        print(f"Graph import failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
