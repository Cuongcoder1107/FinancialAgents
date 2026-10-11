"""Parse the extracted financial report into sections, subsections and chunks.

The parser is intentionally based on the structure present in the extracted TXT:
page markers, numbered headings and HTML tables. It does not modify the source
file and keeps table markup intact as table chunks.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable


PAGE_RE = re.compile(r"^===== PAGE (\d+) =====$")
TABLE_RE = re.compile(r"<table\b.*?</table>", re.IGNORECASE | re.DOTALL)
TOP_NUMBERED_RE = re.compile(r"^(\d+)\.\s+(.+?)\s*$")
SUB_NUMBERED_RE = re.compile(r"^(\d+\.\d+)\s+(.+?)\s*$")
TEXT_CHUNK_SIZE = 1000
TEXT_CHUNK_OVERLAP = 150

REPORT_HEADINGS = (
    "MỤC LỤC",
    "THÔNG TIN CHUNG",
    "BÁO CÁO CỦA BAN TỔNG GIÁM ĐỐC",
    "BÁO CÁO KIỂM TOÁN ĐỘC LẬP",
    "BẢNG CÂN ĐỐI KẾ TOÁN HỢP NHẤT",
    "BÁO CÁO KẾT QUẢ HOẠT ĐỘNG KINH DOANH HỢP NHẤT",
    "BÁO CÁO LƯU CHUYỂN TIỀN TỆ HỢP NHẤT",
    "THUYẾT MINH BÁO CÁO TÀI CHÍNH HỢP NHẤT",
)

TEST_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TEST_DIR))

from build_graph.parsing.metadata_extractor import extract_metadata


@dataclass
class Chunk:
    """A smallest extracted unit, either a paragraph or an HTML table."""

    id: str
    type: str
    text: str
    page_start: int | None
    page_end: int | None


@dataclass
class Subsection:
    id: str
    title: str
    heading: str
    page_start: int | None
    page_end: int | None
    chunks: list[Chunk] = field(default_factory=list)


@dataclass
class Section:
    id: str
    title: str
    heading: str
    page_start: int | None
    page_end: int | None
    chunks: list[Chunk] = field(default_factory=list)
    subsections: list[Subsection] = field(default_factory=list)


def _normalise(text: str) -> str:
    """Collapse layout whitespace without changing characters or numbers."""

    return re.sub(r"[ \t]+", " ", text.strip())


def _is_report_heading(text: str) -> bool:
    upper = text.upper()
    if (
        upper.startswith("BÁO CÁO ")
        and "HỢP NHẤT" in upper
        and upper != "BÁO CÁO TÀI CHÍNH HỢP NHẤT"
        and _is_all_caps_heading(text)
    ):
        return True
    return any(
        upper == heading
        or (upper.startswith(f"{heading} ") and "(TIẾP THEO)" in upper)
        for heading in REPORT_HEADINGS
    )


def _is_all_caps_heading(text: str) -> bool:
    """Recognise short OCR headings such as 'CƠ CẤU TỔ CHỨC'."""

    letters = [char for char in text if char.isalpha()]
    if not letters or len(text) > 180:
        return False
    return sum(char.isupper() for char in letters) / len(letters) >= 0.85


def _heading_kind(text: str) -> tuple[str, str] | None:
    text = _normalise(text)
    subsection_match = SUB_NUMBERED_RE.match(text)
    if subsection_match:
        return "subsection", text

    top_match = TOP_NUMBERED_RE.match(text)
    if top_match:
        return "section", text

    if _is_report_heading(text):
        return "section", text

    if _is_all_caps_heading(text):
        return "subsection", text

    return None


def _is_repeated_layout_line(text: str) -> bool:
    """Drop page furniture while retaining the page number as metadata."""

    if text.isdigit() or text in {"B01-DN/HN", "B09-DN/HN"}:
        return True
    if text == "Công ty Cổ phần Nhựa An Phát Xanh":
        return True
    if text.startswith("THUYẾT MINH BÁO CÁO TÀI CHÍNH HỢP NHẤT (tiếp theo)"):
        return True
    return False


def _iter_tokens(lines: Iterable[str]):
    """Yield ('text'|'table', content, page_start, page_end) tokens."""

    page: int | None = None
    text_lines: list[str] = []
    text_pages: list[int] = []

    def flush_text():
        nonlocal text_lines, text_pages
        if text_lines:
            text = "\n".join(text_lines).strip()
            if text:
                yield "text", text, min(text_pages, default=None), max(text_pages, default=None)
        text_lines = []
        text_pages = []

    for raw_line in lines:
        line = raw_line.rstrip("\r\n")
        page_match = PAGE_RE.match(line.strip())
        if page_match:
            yield from flush_text()
            page = int(page_match.group(1))
            continue

        if not line.strip():
            yield from flush_text()
            continue

        cursor = 0
        for table_match in TABLE_RE.finditer(line):
            before = line[cursor : table_match.start()].strip()
            if before:
                text_lines.append(before)
                if page is not None:
                    text_pages.append(page)
                yield from flush_text()
            else:
                yield from flush_text()

            yield "table", table_match.group(0), page, page
            cursor = table_match.end()

        after = line[cursor:].strip()
        if after:
            text_lines.append(after)
            if page is not None:
                text_pages.append(page)

    yield from flush_text()


def _split_text(text: str) -> list[str]:
    """Split a text block into max-size character chunks with fixed overlap."""

    if len(text) <= TEXT_CHUNK_SIZE:
        return [text]

    chunks: list[str] = []
    step = TEXT_CHUNK_SIZE - TEXT_CHUNK_OVERLAP
    start = 0
    while start < len(text):
        end = min(start + TEXT_CHUNK_SIZE, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start += step
    return chunks


def parse_report(input_path: Path) -> dict:
    source_text = input_path.read_text(encoding="utf-8")
    sections: list[Section] = []
    current_section: Section | None = None
    current_subsection: Subsection | None = None
    chunk_number = 0
    pending_text: list[tuple[str, int | None, int | None]] = []

    def target_chunks() -> list[Chunk] | None:
        if current_subsection is not None:
            return current_subsection.chunks
        if current_section is not None:
            return current_section.chunks
        return None

    def flush_pending() -> None:
        nonlocal chunk_number
        destination = target_chunks()
        if destination is None or not pending_text:
            pending_text.clear()
            return
        text = "\n\n".join(item[0] for item in pending_text).strip()
        if text and not _is_repeated_layout_line(text):
            start_pages = [item[1] for item in pending_text if item[1] is not None]
            end_pages = [item[2] for item in pending_text if item[2] is not None]
            for text_chunk in _split_text(text):
                chunk_number += 1
                destination.append(
                    Chunk(
                        id=f"chunk-{chunk_number:05d}",
                        type="text",
                        text=text_chunk,
                        page_start=min(start_pages, default=None),
                        page_end=max(end_pages, default=None),
                    )
                )
        pending_text.clear()

    for token_type, content, page_start, page_end in _iter_tokens(
        source_text.splitlines()
    ):
        if token_type == "table":
            flush_pending()
            destination = target_chunks()
            if destination is None:
                continue
            chunk_number += 1
            destination.append(
                Chunk(
                    id=f"chunk-{chunk_number:05d}",
                    type="table",
                    text=content,
                    page_start=page_start,
                    page_end=page_end,
                )
            )
            continue

        if _is_repeated_layout_line(content):
            continue

        heading = _heading_kind(content) if "\n" not in content else None
        if heading:
            if "(tiếp theo)" in content.lower() and current_section is not None:
                flush_pending()
                continue
            flush_pending()
            kind, title = heading
            if kind == "section":
                current_section = Section(
                    id=f"section-{len(sections) + 1:03d}",
                    title=title,
                    heading=title,
                    page_start=page_start,
                    page_end=page_end,
                )
                sections.append(current_section)
                current_subsection = None
            elif current_section is not None:
                current_subsection = Subsection(
                    id=f"{current_section.id}-subsection-{len(current_section.subsections) + 1:03d}",
                    title=title,
                    heading=title,
                    page_start=page_start,
                    page_end=page_end,
                )
                current_section.subsections.append(current_subsection)
            continue

        if current_section is not None:
            pending_text.append((content, page_start, page_end))

    flush_pending()

    result = {
        "source": str(input_path),
        "encoding": "utf-8",
        "schema": "section > subsection > chunk",
        "chunk_types": ["text", "table"],
        "metadata": extract_metadata(source_text, input_path.name),
        "sections": [asdict(section) for section in sections],
    }
    return result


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


if __name__ == "__main__":
    main()