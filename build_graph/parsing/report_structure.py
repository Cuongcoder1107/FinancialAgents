"""Structure-aware parsing of extracted financial-report text.

The extracted TXT has page markers (`===== PAGE n =====`), plain text lines and
single-line HTML tables. Instead of guessing headings from numbering, this module:

1. splits the text into pages and learns repeated page furniture per file;
2. classifies every page into a statement (balance sheet, income statement, cash
   flow, notes, ...) from its heading, so the hierarchy no longer depends on
   OCR-noisy numbered lines;
3. inside the notes, opens one subsection per note item (`3. PHẢI THU ...`),
   reading headings from text lines and from the first cells of tables;
4. adds structured table rows and a quality report.

The output keeps the `section > subsection > chunk` schema used downstream.
"""

from __future__ import annotations

import html
import re
import unicodedata
from difflib import SequenceMatcher
from typing import Any, Iterable

PAGE_RE = re.compile(r"^===== PAGE (\d+) =====$")
TABLE_RE = re.compile(r"<table\b.*?</table>", re.IGNORECASE | re.DOTALL)
ROW_RE = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.IGNORECASE | re.DOTALL)
CELL_RE = re.compile(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", re.IGNORECASE | re.DOTALL)
TAG_RE = re.compile(r"<[^>]+>")

NOTE_ITEM_RE = re.compile(r"^(\d{1,2})\.\s+(\S.{2,170})$")
ROMAN_RE = re.compile(r"^([IVX]{1,5})\.\s+(\S.{2,170})$")
CODE_RE = re.compile(r"^\d{2,3}[a-z]?$")
TOTAL_LABEL_CODES = {"tong cong tai san": "270", "tong cong nguon von": "440"}
MERGED_CODE_RE = re.compile(r"^(\d{3}[a-z]?)\s+(\S.*)$")
PAGE_NUMBER_RE = re.compile(r"^\d{1,3}$")
FORM_CODE_RE = re.compile(r"^B\d{2}[a-z]?\s*-\s*D", re.IGNORECASE)

TEXT_CHUNK_SIZE = 1000
TEXT_CHUNK_OVERLAP = 150
HEADER_SCAN_ITEMS = 12
FURNITURE_SCAN_ITEMS = 8

STATEMENT_TITLES = {
    "general": "THÔNG TIN CHUNG",
    "management_report": "BÁO CÁO CỦA BAN ĐIỀU HÀNH",
    "audit_report": "BÁO CÁO KIỂM TOÁN ĐỘC LẬP",
    "balance_sheet": "BẢNG CÂN ĐỐI KẾ TOÁN",
    "income_statement": "BÁO CÁO KẾT QUẢ HOẠT ĐỘNG KINH DOANH",
    "cash_flow": "BÁO CÁO LƯU CHUYỂN TIỀN TỆ",
    "equity_changes": "BÁO CÁO BIẾN ĐỘNG VỐN CHỦ SỞ HỮU",
    "notes": "THUYẾT MINH BÁO CÁO TÀI CHÍNH",
}
PRIMARY_STATEMENTS = ("balance_sheet", "income_statement", "cash_flow", "equity_changes")
REQUIRED_STATEMENTS = ("balance_sheet", "income_statement", "cash_flow", "notes")

# Order matters: the first matching line on a page decides its statement.
HEADING_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("balance_sheet", re.compile(r"bang can doi ke toan|bao cao tinh hinh tai chinh|can doi ke toan|balance sheet|statement of financial position")),
    ("income_statement", re.compile(r"ket qua hoat dong kinh doanh|bao cao ket qua kinh doanh|bao cao ket qua hoat dong|income statement|statement of (profit|comprehensive income)")),
    ("cash_flow", re.compile(r"luu chuyen tien|cash flows?")),
    ("equity_changes", re.compile(r"(bien|thay) doi von chu so huu|changes in (owners'? )?equity")),
    ("notes", re.compile(r"thuyet minh bao cao tai chinh|ban thuyet minh|notes to the (consolidated |separate )?financial statements")),
    ("audit_report", re.compile(r"bao cao kiem toan|kiem toan doc lap|independent auditors?'? report")),
    (
        "management_report",
        re.compile(r"bao cao (cua )?(ban|hoi dong) (tong )?(giam doc|dieu hanh|quan tri)|bao cao cua tong giam doc"),
    ),
]
WEAK_NOTES_RE = re.compile(r"^(i\.?|1\.?)\s*dac diem hoat dong")


def fold(text: str) -> str:
    """Lowercase, remove diacritics and collapse spaces, so OCR accents do not matter."""

    text = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    text = "".join(char for char in text if unicodedata.category(char) != "Mn")
    return re.sub(r"\s+", " ", text.lower()).strip()


def caps_ratio(text: str) -> float:
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return 0.0
    return sum(char.isupper() for char in letters) / len(letters)


def clean_cell(raw: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(TAG_RE.sub(" ", raw))).strip()


# --------------------------------------------------------------------------- pages


def split_pages(source_text: str) -> list[dict[str, Any]]:
    """Return pages as {'number', 'items': [('text'|'table', content)]}."""

    pages: list[dict[str, Any]] = []
    page: dict[str, Any] | None = None
    block: list[str] = []

    def flush_block() -> None:
        nonlocal block
        if block and page is not None:
            text = "\n".join(block).strip()
            if text:
                page["items"].append(("text", text))
        block = []

    for raw_line in source_text.splitlines():
        line = raw_line.rstrip("\r\n")
        page_match = PAGE_RE.match(line.strip())
        if page_match:
            flush_block()
            page = {"number": int(page_match.group(1)), "items": []}
            pages.append(page)
            continue
        if page is None:
            page = {"number": 0, "items": []}
            pages.append(page)
        if not line.strip():
            flush_block()
            continue
        cursor = 0
        for table_match in TABLE_RE.finditer(line):
            before = line[cursor : table_match.start()].strip()
            if before:
                block.append(before)
            flush_block()
            page["items"].append(("table", table_match.group(0)))
            cursor = table_match.end()
        after = line[cursor:].strip()
        if after:
            block.append(after)
    flush_block()
    return pages


def _is_single_line(text: str) -> bool:
    return "\n" not in text


def find_furniture(pages: list[dict[str, Any]]) -> set[str]:
    """Learn per-file repeated header lines (company, address, report title) with fuzzy matching."""

    representatives: list[str] = []
    counts: list[int] = []
    cache: dict[str, int] = {}
    for page in pages:
        seen: set[int] = set()
        scanned = 0
        for kind, content in page["items"]:
            if scanned >= FURNITURE_SCAN_ITEMS:
                break
            scanned += 1
            if kind != "text" or not _is_single_line(content):
                continue
            folded = fold(content)
            if len(folded) < 4:
                continue
            index = cache.get(folded)
            if index is None:
                for candidate, rep in enumerate(representatives):
                    if abs(len(rep) - len(folded)) > max(6, len(rep) // 5):
                        continue
                    matcher = SequenceMatcher(None, rep, folded)
                    if matcher.quick_ratio() >= 0.85 and matcher.ratio() >= 0.85:
                        index = candidate
                        break
                if index is None:
                    representatives.append(folded)
                    counts.append(0)
                    index = len(representatives) - 1
                cache[folded] = index
            if index not in seen:
                seen.add(index)
                counts[index] += 1
    threshold = max(3, int(0.35 * len(pages)))
    furniture_indexes = {i for i, count in enumerate(counts) if count >= threshold}
    return {folded for folded, index in cache.items() if index in furniture_indexes}


# ---------------------------------------------------------------- classification


def detect_heading(text: str) -> str | None:
    """Return the statement a short block (or one of its first lines) is the heading of, if any."""

    lines = [line.strip() for line in text.splitlines() if line.strip()][:3]
    for line in lines:
        if len(line) > 110:
            continue
        folded = fold(line)
        for statement, pattern in HEADING_PATTERNS:
            match = pattern.search(folded)
            if match and (caps_ratio(line) >= 0.6 or match.start() <= 12):
                return statement
    return None


def classify_pages(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach 'statement', 'heading' and 'heading_index' to each page."""

    current = "general"
    notes_started = False
    for page in pages:
        items = page["items"]
        head = items[:HEADER_SCAN_ITEMS]
        is_toc = any(
            kind == "text" and _is_single_line(content) and fold(content) in {"muc luc", "noi dung"}
            for kind, content in head
        )
        detected: str | None = None
        heading_text: str | None = None
        heading_index: int | None = None
        if not is_toc:
            for index, (kind, content) in enumerate(head):
                if kind != "text":
                    continue
                statement = detect_heading(content)
                if statement is not None:
                    detected, heading_text, heading_index = statement, content, index
                    break
            if detected is None and current in PRIMARY_STATEMENTS:
                for index, (kind, content) in enumerate(head):
                    if kind == "text" and _is_single_line(content) and WEAK_NOTES_RE.match(fold(content)):
                        detected, heading_text, heading_index = "notes", content, index
                        break
        if detected is not None:
            if notes_started and detected != "notes":
                detected = None
        if detected is not None:
            current = detected
            if detected == "notes":
                notes_started = True
        page["statement"] = current
        page["heading"] = heading_text if detected is not None else None
        page["heading_index"] = heading_index if detected is not None else None
        page["is_toc"] = is_toc
    return pages


# ------------------------------------------------------------------------ tables


def parse_table_rows(table_html: str) -> list[list[str]]:
    rows: list[list[str]] = []
    for row_match in ROW_RE.finditer(table_html):
        cells = [clean_cell(cell) for cell in CELL_RE.findall(row_match.group(1))]
        if any(cells):
            rows.append(cells)
    return rows


def structured_rows(rows: list[list[str]], max_rows: int = 250) -> list[dict[str, Any]]:
    """Compact rows: label, accounting code (Mã số) and the remaining cells."""

    result: list[dict[str, Any]] = []
    for cells in rows[:max_rows]:
        if CODE_RE.match(cells[0].replace(" ", "")) and len(cells) > 1:
            label = cells[1]
            result.append({"label": label, "code": cells[0].replace(" ", ""), "cells": cells[2:]})
            continue
        merged = MERGED_CODE_RE.match(cells[0])
        if merged and len(cells) > 1 and not CODE_RE.match(cells[1].replace(" ", "")):
            result.append({"label": merged.group(2), "code": merged.group(1), "cells": cells[1:]})
            continue
        code_index = next(
            (
                index
                for index in range(1, min(len(cells), 4))
                if CODE_RE.match(cells[index].replace(" ", ""))
            ),
            None,
        )
        if code_index is None:
            label, code, rest = cells[0], None, cells[1:]
        else:
            label = " ".join(cell for cell in cells[:code_index] if cell)
            code = cells[code_index].replace(" ", "")
            rest = cells[code_index + 1 :]
        result.append({"label": label, "code": code, "cells": rest})
    for row in result:
        by_label = TOTAL_LABEL_CODES.get(fold(row["label"])) or TOTAL_LABEL_CODES.get(
            fold(row["cells"][0]) if row["cells"] else ""
        )
        if by_label:
            row["code"] = by_label
    return result


def table_headings(rows: list[list[str]]) -> tuple[str | None, tuple[str, str] | None, str | None]:
    """Find (group heading, note item (no, title), table title) in the first rows of a table."""

    group: str | None = None
    note: tuple[str, str] | None = None
    title: str | None = None
    for cells in rows[:4]:
        first = next((cell for cell in cells if cell), "")
        if not first:
            continue
        roman = ROMAN_RE.match(first)
        numbered = NOTE_ITEM_RE.match(first)
        if roman and group is None:
            group = first
        elif numbered and note is None and caps_ratio(numbered.group(2)) >= 0.6:
            note = (numbered.group(1), first)
        elif title is None and caps_ratio(first) >= 0.8 and len(first) <= 120 and fold(first) != "chi tieu":
            title = first
        if len([cell for cell in cells if cell]) > 3 and not (roman or numbered):
            break  # reached the column header or data rows
    return group, note, title


def to_number(value: str) -> int | None:
    text = value.strip()
    if not text or not re.fullmatch(r"\(?-?[\d.,\s]+\)?", text):
        return None
    digits = re.sub(r"[^\d]", "", text)
    if not digits:
        return None
    number = int(digits)
    return -number if text.startswith("(") or text.startswith("-") else number


# ------------------------------------------------------------------------- build


def _is_noise_line(text: str, furniture: set[str]) -> bool:
    if not _is_single_line(text):
        return False
    stripped = text.strip()
    if PAGE_NUMBER_RE.match(stripped) or FORM_CODE_RE.match(stripped):
        return True
    if fold(stripped) in furniture:
        return True
    alpha = [char for char in stripped if char.isalpha()]
    if len(stripped) <= 25 and len(stripped.split()) <= 4 and alpha and caps_ratio(stripped) >= 0.85:
        return not (ROMAN_RE.match(stripped) or NOTE_ITEM_RE.match(stripped))
    return False


def split_text(text: str) -> list[str]:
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


class _Builder:
    def __init__(self) -> None:
        self.sections: list[dict[str, Any]] = []
        self.section: dict[str, Any] | None = None
        self.subsection: dict[str, Any] | None = None
        self.group: str | None = None
        self.chunk_number = 0
        self.pending: list[tuple[str, int]] = []

    def start_section(self, statement: str, heading: str | None, page: int) -> None:
        self.flush_text()
        self.section = {
            "id": f"section-{len(self.sections) + 1:03d}",
            "title": STATEMENT_TITLES[statement],
            "heading": heading or STATEMENT_TITLES[statement],
            "statement": statement,
            "page_start": page,
            "page_end": page,
            "chunks": [],
            "subsections": [],
        }
        self.sections.append(self.section)
        self.subsection = None
        self.group = None

    def start_subsection(self, title: str, note_no: str | None, page: int) -> None:
        assert self.section is not None
        self.flush_text()
        self.subsection = {
            "id": f"{self.section['id']}-subsection-{len(self.section['subsections']) + 1:03d}",
            "title": title,
            "heading": title,
            "note_no": note_no,
            "note_group": self.group,
            "page_start": page,
            "page_end": page,
            "chunks": [],
        }
        self.section["subsections"].append(self.subsection)

    def _destination(self) -> dict[str, Any]:
        assert self.section is not None
        return self.subsection if self.subsection is not None else self.section

    def _add_chunk(self, chunk_type: str, text: str, page_start: int, page_end: int, extra: dict[str, Any]) -> None:
        destination = self._destination()
        self.chunk_number += 1
        chunk = {
            "id": f"chunk-{self.chunk_number:05d}",
            "type": chunk_type,
            "text": text,
            "page_start": page_start,
            "page_end": page_end,
            "statement": self.section["statement"],  # type: ignore[index]
        }
        if self.subsection is not None:
            chunk["note_no"] = self.subsection["note_no"]
            chunk["note_title"] = self.subsection["title"]
        if self.group:
            chunk["note_group"] = self.group
        chunk.update(extra)
        destination["chunks"].append(chunk)
        for node in (destination, self.section):
            node["page_start"] = min(node["page_start"], page_start)  # type: ignore[index]
            node["page_end"] = max(node["page_end"], page_end)  # type: ignore[index]

    def add_text(self, text: str, page: int) -> None:
        self.pending.append((text, page))

    def flush_text(self) -> None:
        if not self.pending or self.section is None:
            self.pending = []
            return
        text = "\n\n".join(item[0] for item in self.pending).strip()
        pages = [item[1] for item in self.pending]
        self.pending = []
        if not text:
            return
        for part in split_text(text):
            self._add_chunk("text", part, min(pages), max(pages), {})

    def add_table(self, table_html: str, page: int, extra: dict[str, Any]) -> None:
        self.flush_text()
        self._add_chunk("table", table_html, page, page, extra)


def parse_structure(source_text: str) -> dict[str, Any]:
    """Parse extracted TXT into sections/subsections/chunks plus a quality report."""

    pages = split_pages(source_text)
    furniture = find_furniture(pages)
    classify_pages(pages)

    builder = _Builder()
    warnings: list[str] = []
    for page in pages:
        statement = page["statement"]
        number = page["number"]
        if builder.section is None or builder.section["statement"] != statement:
            builder.start_section(statement, page["heading"], number)
        elif page["heading"] and builder.section["heading"] == STATEMENT_TITLES[statement]:
            builder.section["heading"] = page["heading"]
        in_notes = statement == "notes"

        for index, (kind, content) in enumerate(page["items"]):
            if kind == "table":
                rows = parse_table_rows(content)
                extra: dict[str, Any] = {}
                if rows:
                    extra["table_header"] = rows[0]
                    if len(rows) <= 250:
                        extra["table_rows"] = structured_rows(rows)
                if in_notes and rows:
                    group, note, title = table_headings(rows)
                    if group:
                        builder.group = group
                    if note:
                        builder.start_subsection(note[1], note[0], number)
                    if title:
                        extra["table_title"] = title
                builder.add_table(content, number, extra)
                continue

            if index == page["heading_index"] or _is_noise_line(content, furniture):
                continue
            if in_notes and _is_single_line(content):
                roman = ROMAN_RE.match(content)
                if roman:
                    builder.flush_text()
                    builder.group = content
                    continue
                numbered = NOTE_ITEM_RE.match(content)
                if numbered and not content.rstrip().endswith((";", ",")):
                    builder.start_subsection(content, numbered.group(1), number)
                    continue
            builder.add_text(content, number)
    builder.flush_text()

    _number_statement_parts(builder.sections)
    quality = build_quality(builder.sections, pages, warnings)
    return {"sections": builder.sections, "quality": quality}


def _number_statement_parts(sections: list[dict[str, Any]]) -> None:
    """Label tables of a statement split over several pages as part i of n."""

    for section in sections:
        if section["statement"] not in PRIMARY_STATEMENTS:
            continue
        tables = [chunk for chunk in section["chunks"] if chunk["type"] == "table"]
        for position, chunk in enumerate(tables, start=1):
            chunk["statement_part"] = position
            chunk["statement_parts"] = len(tables)


def build_quality(sections: list[dict[str, Any]], pages: list[dict[str, Any]], warnings: list[str]) -> dict[str, Any]:
    found = [section["statement"] for section in sections]
    for statement in REQUIRED_STATEMENTS:
        if statement not in found:
            warnings.append(f"missing statement: {statement}")

    balance_rows: dict[str, list[int]] = {}
    for section in sections:
        if section["statement"] != "balance_sheet":
            continue
        for chunk in section["chunks"]:
            for row in chunk.get("table_rows", []):
                if row["code"] in {"270", "440"}:
                    values = [n for n in (to_number(cell) for cell in row["cells"]) if n is not None and abs(n) >= 100]
                    if values:
                        balance_rows.setdefault(row["code"], values)
    if "270" in balance_rows and "440" in balance_rows:
        if balance_rows["270"] != balance_rows["440"]:
            warnings.append(
                f"balance check failed: total assets {balance_rows['270']} != total equity+liabilities {balance_rows['440']}"
            )
    elif "balance_sheet" in found:
        warnings.append("balance check skipped: row 270 or 440 not found")

    return {
        "page_count": len(pages),
        "statements": found,
        "table_count": sum(
            sum(c["type"] == "table" for c in s["chunks"])
            + sum(sum(c["type"] == "table" for c in ss["chunks"]) for ss in s["subsections"])
            for s in sections
        ),
        "warnings": warnings,
    }


def iter_chunks(sections: Iterable[dict[str, Any]]) -> Iterable[dict[str, Any]]:
    for section in sections:
        yield from section["chunks"]
        for subsection in section["subsections"]:
            yield from subsection["chunks"]
