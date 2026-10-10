"""Build compact hierarchical outlines from parsed financial-report JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class DocumentOutlineError(RuntimeError):
    """Raised when a parsed report cannot be converted to an outline."""


def _safe_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None


def _text_preview(text: Any, *, max_chars: int) -> str | None:
    if not isinstance(text, str):
        return None
    compact = " ".join(text.split())
    if not compact:
        return None
    if len(compact) <= max_chars:
        return compact
    return f"{compact[: max_chars - 3].rstrip()}..."


def _chunk_outline(chunk: dict[str, Any], *, include_previews: bool, preview_chars: int) -> dict[str, Any]:
    chunk_type = chunk.get("type")
    item: dict[str, Any] = {
        "id": chunk.get("id") or chunk.get("source_chunk_id") or chunk.get("chunk_id"),
        "type": chunk_type,
        "page_start": _safe_int(chunk.get("page_start")),
        "page_end": _safe_int(chunk.get("page_end")),
    }
    if chunk_type == "table":
        item["table_description"] = chunk.get("table_description")
        item["table_unit"] = chunk.get("table_unit")
    if include_previews:
        item["preview"] = _text_preview(chunk.get("text"), max_chars=preview_chars)
    return {key: value for key, value in item.items() if value is not None}


def _scope_chunk_counts(scope: dict[str, Any]) -> dict[str, int]:
    counts = {"text": 0, "table": 0, "total": 0}
    for chunk in scope.get("chunks") or []:
        if not isinstance(chunk, dict):
            continue
        counts["total"] += 1
        chunk_type = chunk.get("type")
        if chunk_type in {"text", "table"}:
            counts[chunk_type] += 1
    return counts


def _table_summary(chunk: dict[str, Any], *, table_index: int, parent_title: str | None = None) -> dict[str, Any]:
    item: dict[str, Any] = {
        "id": chunk.get("id") or chunk.get("source_chunk_id") or chunk.get("chunk_id"),
        "description": chunk.get("table_description"),
    }
    return {key: value for key, value in item.items() if value is not None}


def build_section_table_outline(parsed_report: dict[str, Any]) -> dict[str, Any]:
    """Return section-level outline with table summaries only.

    The result is intentionally small for LLM routing: every section title is
    kept, and tables are listed only under the section that contains them.
    Text chunks and non-table subsections are omitted.
    """

    if not isinstance(parsed_report, dict):
        raise DocumentOutlineError("Parsed report must be an object.")
    sections = parsed_report.get("sections")
    if not isinstance(sections, list):
        raise DocumentOutlineError("Parsed report must contain a sections list.")

    outline_sections: list[dict[str, Any]] = []
    for section_index, section in enumerate(sections):
        if not isinstance(section, dict):
            continue
        tables: list[dict[str, Any]] = []
        for chunk in section.get("chunks") or []:
            if isinstance(chunk, dict) and chunk.get("type") == "table":
                tables.append(_table_summary(chunk, table_index=len(tables)))

        for subsection in section.get("subsections") or []:
            if not isinstance(subsection, dict):
                continue
            subsection_title = subsection.get("title")
            for chunk in subsection.get("chunks") or []:
                if isinstance(chunk, dict) and chunk.get("type") == "table":
                    tables.append(
                        _table_summary(
                            chunk,
                            table_index=len(tables),
                            parent_title=subsection_title if isinstance(subsection_title, str) else None,
                        )
                    )

        section_item: dict[str, Any] = {
            "id": section.get("id"),
            "title": section.get("title"),
        }
        if tables:
            section_item["tables"] = tables
        outline_sections.append({key: value for key, value in section_item.items() if value is not None})

    return {"sections": outline_sections}


def build_document_outline(
    parsed_report: dict[str, Any],
    *,
    include_chunks: bool = True,
    include_previews: bool = False,
    preview_chars: int = 220,
) -> dict[str, Any]:
    """Return a compact section/subsection/chunk tree for LLM navigation.

    The outline intentionally avoids full chunk text. For table chunks it keeps
    the table description and unit so an LLM can choose the likely section/chunk
    before a later retrieval step loads the full table text.
    """

    if not isinstance(parsed_report, dict):
        raise DocumentOutlineError("Parsed report must be an object.")
    sections = parsed_report.get("sections")
    if not isinstance(sections, list):
        raise DocumentOutlineError("Parsed report must contain a sections list.")
    if preview_chars < 40:
        raise DocumentOutlineError("preview_chars must be at least 40.")

    outline_sections: list[dict[str, Any]] = []
    for section_index, section in enumerate(sections):
        if not isinstance(section, dict):
            continue
        section_item: dict[str, Any] = {
            "index": section_index,
            "id": section.get("id"),
            "title": section.get("title"),
            "page_start": _safe_int(section.get("page_start")),
            "page_end": _safe_int(section.get("page_end")),
            "chunk_counts": _scope_chunk_counts(section),
            "subsections": [],
        }
        if include_chunks:
            section_item["chunks"] = [
                _chunk_outline(chunk, include_previews=include_previews, preview_chars=preview_chars)
                for chunk in section.get("chunks") or []
                if isinstance(chunk, dict)
            ]

        for subsection_index, subsection in enumerate(section.get("subsections") or []):
            if not isinstance(subsection, dict):
                continue
            subsection_item: dict[str, Any] = {
                "index": subsection_index,
                "id": subsection.get("id"),
                "title": subsection.get("title"),
                "page_start": _safe_int(subsection.get("page_start")),
                "page_end": _safe_int(subsection.get("page_end")),
                "chunk_counts": _scope_chunk_counts(subsection),
            }
            if include_chunks:
                subsection_item["chunks"] = [
                    _chunk_outline(chunk, include_previews=include_previews, preview_chars=preview_chars)
                    for chunk in subsection.get("chunks") or []
                    if isinstance(chunk, dict)
                ]
            section_item["subsections"].append(
                {key: value for key, value in subsection_item.items() if value not in (None, [])}
            )

        outline_sections.append(
            {key: value for key, value in section_item.items() if value not in (None, [])}
        )

    return {
        "schema": "document > section > subsection > chunk_summary",
        "metadata": parsed_report.get("metadata") or {},
        "source": parsed_report.get("source"),
        "sections": outline_sections,
    }


def build_document_outline_from_file(
    path: str | Path,
    *,
    include_chunks: bool = True,
    include_previews: bool = False,
    preview_chars: int = 220,
) -> dict[str, Any]:
    """Load a parser JSON file and return its compact outline."""

    report_path = Path(path)
    try:
        parsed_report = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as error:
        raise DocumentOutlineError(f"Could not read parser JSON: {report_path}") from error
    return build_document_outline(
        parsed_report,
        include_chunks=include_chunks,
        include_previews=include_previews,
        preview_chars=preview_chars,
    )


def build_section_table_outline_from_file(path: str | Path) -> dict[str, Any]:
    """Load a parser JSON file and return a section/table-only outline."""

    report_path = Path(path)
    try:
        parsed_report = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as error:
        raise DocumentOutlineError(f"Could not read parser JSON: {report_path}") from error
    return build_section_table_outline(parsed_report)

