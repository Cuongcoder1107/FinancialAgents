"""Parse the extracted financial report into sections, subsections and chunks.

Parsing is structure-aware (see report_structure.py): pages are classified into
financial statements, note items become subsections, tables keep their rows, and
quality checks are reported. The source file is never modified.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

TEST_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TEST_DIR))

from build_graph.parsing.metadata_extractor import extract_metadata
from build_graph.parsing.report_structure import parse_structure


def parse_report(input_path: Path, metadata: dict | None = None) -> dict:
    source_text = input_path.read_text(encoding="utf-8")
    structure = parse_structure(source_text)
    if metadata is None:
        metadata = extract_metadata(source_text)
    return {
        "source": str(input_path),
        "encoding": "utf-8",
        "schema": "section > subsection > chunk",
        "chunk_types": ["text", "table"],
        "metadata": metadata,
        "sections": structure["sections"],
        "quality": structure["quality"],
    }


def _metadata_output_path(metadata: dict[str, str | int | None]) -> Path:
    """Build a stable output name from the extracted document metadata."""

    stock_symbol = str(metadata.get("stock_symbol") or "unknown_stock").strip()
    reporting_period = str(metadata.get("reporting_period") or "unknown_period").strip()
    report_year = str(metadata.get("report_year") or "unknown_year").strip()
    safe_parts = [re.sub(r"[^\w.-]+", "_", part, flags=re.UNICODE) for part in (
        stock_symbol,
        reporting_period,
        report_year,
    )]
    stock_directory = safe_parts[0]
    return TEST_DIR / "build_graph" / "parsing" / stock_directory / f"{'_'.join(safe_parts)}.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=TEST_DIR / "data" / "AAA_Baocaotaichinh_2024_Kiemtoan_Hopnhat_extracted.txt",
        help="TXT file extracted from the report",
    )
    parser.add_argument("-o", "--output", type=Path, help="Optional JSON output path")
    args = parser.parse_args()

    result = parse_report(args.input)
    output_path = args.output or _metadata_output_path(result["metadata"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    sections = result["sections"]
    subsection_count = sum(len(section["subsections"]) for section in sections)
    chunk_count = sum(
        len(section["chunks"]) + sum(len(subsection["chunks"]) for subsection in section["subsections"])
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
    print(f"Wrote {output_path}")
    print(f"Sections: {len(sections)} | Subsections: {subsection_count} | Chunks: {chunk_count} | Tables: {table_count}")
    for warning in result["quality"]["warnings"]:
        print(f"WARNING: {warning}")


if __name__ == "__main__":
    main()