"""Run the financial-report pipeline steps.

Steps:
1. Parse an extracted TXT report into structured JSON.
2. Add table descriptions and embeddings to parser JSON chunks.
3. Import the embedded parser JSON into Neo4j.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path


PIPELINE_DIR = Path(__file__).resolve().parent
TEST_DIR = PIPELINE_DIR.parent

sys.path.insert(0, str(PIPELINE_DIR / "parsing"))
sys.path.insert(0, str(PIPELINE_DIR / "embedding"))
sys.path.insert(0, str(PIPELINE_DIR / "build_graph"))

from build_embeddings import embed_parser_jsons
from build_neo4j_graph import build_graph, neo4j_config, parser_json_paths, read_parser_result
from parse_financial_report import _metadata_output_path, parse_report


LOGGER = logging.getLogger(__name__)
DATA_DIR = TEST_DIR / "data"


def parser_txt_paths() -> list[Path]:
    candidates = sorted(DATA_DIR.rglob("*.txt"))
    if not candidates:
        raise FileNotFoundError(f"No TXT input found in {DATA_DIR}.")
    return candidates


def write_parser_result(input_path: Path, output_path: Path | None = None) -> Path:
    result = parse_report(input_path)
    parser_output = output_path or _metadata_output_path(result["metadata"])
    parser_output.parent.mkdir(parents=True, exist_ok=True)
    parser_output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    sections = result["sections"]
    subsection_count = sum(len(section["subsections"]) for section in sections)
    chunk_count = sum(
        len(section["chunks"])
        + sum(len(subsection["chunks"]) for subsection in section["subsections"])
        for section in sections
    )
    table_count = sum(
        sum(chunk["type"] == "table" for chunk in section["chunks"])
        + sum(
            sum(chunk["type"] == "table" for chunk in subsection["chunks"])
            for subsection in section["subsections"]
        )
        for section in sections
    )

    print(f"Parser output: {parser_output}")
    print(
        "Parsed "
        f"{len(sections)} sections, {subsection_count} subsections, "
        f"{chunk_count} chunks, {table_count} tables"
    )
    return parser_output


def write_parser_results(input_paths: list[Path], output_path: Path | None = None) -> list[Path]:
    if output_path is not None and len(input_paths) > 1:
        raise ValueError("--output can only be used when parsing one input file.")

    parser_outputs = []
    for input_path in input_paths:
        LOGGER.info("Parsing report: %s", input_path)
        parser_outputs.append(write_parser_result(input_path, output_path))
    return parser_outputs


def import_graph(input_paths: list[Path], reset: bool = False) -> None:
    try:
        from neo4j import GraphDatabase
    except ImportError as error:
        raise RuntimeError("Missing dependency: python -m pip install neo4j") from error

    uri, username, password, database = neo4j_config()
    if not password or password == "your-neo4j-password":
        raise RuntimeError("Set NEO4J_PASSWORD in Test/.env first.")

    driver = GraphDatabase.driver(uri, auth=(username, password))
    try:
        driver.verify_connectivity()
        if reset:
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
        print(
            f"{input_path}: {counts['sections']} sections, "
            f"{counts['subsections']} subsections, {counts['chunks']} chunks"
        )


def write_embedding_results(
    input_paths: list[Path],
    output_path: Path | None = None,
    *,
    batch_size: int | None = None,
    force: bool = False,
) -> list[Path]:
    results = embed_parser_jsons(
        input_paths,
        output_path,
        batch_size=batch_size,
        force=force,
    )
    output_paths = []
    for embedded_path, counts in results:
        output_paths.append(embedded_path)
        print(
            f"Embedding output: {embedded_path} | embedded={counts['embedded']} "
            f"text={counts['embedded_text']} table={counts['embedded_table']} "
            f"tables_described={counts['tables_described']} "
            f"skipped_existing={counts['skipped_existing']} "
            f"tables_skipped_existing={counts['tables_skipped_existing']}"
        )
    return output_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        help=(
            "TXT input for --step parse/all, or JSON input for --step embed/graph. "
            "If omitted, parse uses every TXT in Test/data and embed/graph use every JSON in Test/build_graph/parsing."
        ),
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Parser JSON output path. Also used as a specific graph input for --step graph.",
    )
    parser.add_argument(
        "--step",
        choices=("parse", "embed", "graph", "all"),
        default="all",
        help="Pipeline step to run.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete every Neo4j node and relationship before importing.",
    )
    parser.add_argument(
        "--embedding-batch-size",
        type=int,
        help="Override EMBEDDING_BATCH_SIZE for --step embed/all.",
    )
    parser.add_argument(
        "--force-embed",
        action="store_true",
        help="Regenerate embeddings even when embedding_text_hash matches.",
    )
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()

    if args.step in {"parse", "all"}:
        parse_inputs = [args.input] if args.input is not None else parser_txt_paths()
        parser_outputs = write_parser_results(parse_inputs, args.output)
    else:
        parser_outputs = []

    if args.step in {"embed", "all"}:
        if args.step == "all":
            embed_inputs = parser_outputs
            embed_output = None
        elif args.output is not None:
            embed_inputs = [args.input] if args.input is not None else parser_json_paths()
            embed_output = args.output
        elif args.input is not None:
            embed_inputs = [args.input]
            embed_output = None
        else:
            embed_inputs = parser_json_paths()
            embed_output = None

        embedded_outputs = write_embedding_results(
            embed_inputs,
            embed_output,
            batch_size=args.embedding_batch_size,
            force=args.force_embed,
        )
    else:
        embedded_outputs = []

    if args.step in {"graph", "all"}:
        if args.step == "all":
            graph_inputs = embedded_outputs
        elif args.output is not None:
            graph_inputs = [args.output]
        elif args.input is not None:
            graph_inputs = [args.input]
        else:
            graph_inputs = parser_json_paths()

        import_graph(graph_inputs, reset=args.reset)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
