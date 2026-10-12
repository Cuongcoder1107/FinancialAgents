"""Pure ranking helpers: cosine similarity, keyword match and weighted RRF fusion."""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from typing import Any

from langgraph_agents.retrieval.errors import RetrievalError

QUERY_SYNONYMS = {
    "tong tai san": ("tong cong tai san",),
}


def _normalize_search_text(value: str) -> str:
    decomposed = unicodedata.normalize("NFD", value.casefold())
    without_marks = "".join(char for char in decomposed if unicodedata.category(char) != "Mn")
    return without_marks.replace("đ", "d")


def _tokens(value: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", _normalize_search_text(value))


def _parse_json_property(value: Any, *, property_name: str, chunk_id: str) -> Any:
    if value is None or isinstance(value, (list, dict)):
        return value
    if not isinstance(value, str):
        raise RetrievalError(f"{property_name} on chunk {chunk_id} must be JSON text.")
    try:
        return json.loads(value)
    except json.JSONDecodeError as error:
        raise RetrievalError(f"Invalid {property_name} JSON on chunk {chunk_id}: {error}") from error


def _structured_table_rows(row: dict[str, Any], chunk_id: str) -> tuple[list[dict[str, Any]], list[str]]:
    raw_rows = _parse_json_property(
        row.get("table_rows_json"), property_name="table_rows_json", chunk_id=chunk_id
    )
    raw_header = _parse_json_property(
        row.get("table_header_json"), property_name="table_header_json", chunk_id=chunk_id
    )
    if raw_rows is None:
        return [], []
    if not isinstance(raw_rows, list) or not all(isinstance(item, dict) for item in raw_rows):
        raise RetrievalError(f"table_rows_json on chunk {chunk_id} must contain a list of row objects.")
    if raw_header is not None and (
        not isinstance(raw_header, list) or not all(isinstance(cell, str) for cell in raw_header)
    ):
        raise RetrievalError(f"table_header_json on chunk {chunk_id} must contain a list of strings.")
    return raw_rows, raw_header or []


def _expanded_keywords(keywords: list[str]) -> list[str]:
    expanded: list[str] = []
    seen: set[str] = set()
    for keyword in keywords:
        normalized = _normalize_search_text(keyword)
        candidates = (keyword, *QUERY_SYNONYMS.get(normalized, ()))
        for candidate in candidates:
            folded = _normalize_search_text(candidate)
            if folded and folded not in seen:
                seen.add(folded)
                expanded.append(candidate)
    return expanded


def _matched_table_rows(
    rows: list[dict[str, Any]], header: list[str], keywords: list[str]
) -> list[dict[str, Any]]:
    normalized_keywords = [_normalize_search_text(keyword) for keyword in keywords]
    matches = []
    for table_row in rows:
        label = table_row.get("label")
        code = table_row.get("code")
        cells = table_row.get("cells")
        if not isinstance(label, str):
            continue
        if not isinstance(cells, list) or not all(isinstance(cell, str) for cell in cells):
            raise RetrievalError("Structured table row cells must be a list of strings.")
        searchable = _normalize_search_text(" ".join([label, str(code or ""), *cells]))
        matched_keywords = [
            keyword for keyword, normalized in zip(keywords, normalized_keywords)
            if normalized and normalized in searchable
        ]
        if not matched_keywords:
            continue

        if len(header) == len(cells) + 2:
            value_headers = header[2:]
        elif len(header) == len(cells):
            value_headers = header
        else:
            value_headers = []
        matches.append(
            {
                "label": label,
                "code": code,
                "cells": cells,
                "matched_keywords": matched_keywords,
                "column_values": [
                    {"column": column, "value": value}
                    for column, value in zip(value_headers, cells)
                ],
            }
        )
    return matches


def _bm25_scores(
    corpus: list[tuple[str, dict[str, Any] | None, list[str]]],
    query_terms: list[str],
) -> tuple[dict[str, float], dict[tuple[str, str], float]]:
    if not corpus or not query_terms:
        return {}, {}
    document_frequency: Counter[str] = Counter()
    token_counts: list[Counter[str]] = []
    lengths: list[int] = []
    for _, _, document_tokens in corpus:
        counts = Counter(document_tokens)
        token_counts.append(counts)
        lengths.append(len(document_tokens))
        document_frequency.update(counts.keys())

    average_length = sum(lengths) / len(lengths) or 1.0
    chunk_scores: dict[str, float] = {}
    row_scores: dict[tuple[str, str], float] = {}
    document_count = len(corpus)
    for (chunk_id, row, _), counts, length in zip(corpus, token_counts, lengths):
        score = 0.0
        for term in query_terms:
            frequency = counts.get(term, 0)
            if not frequency:
                continue
            inverse_frequency = math.log(
                1 + (document_count - document_frequency[term] + 0.5)
                / (document_frequency[term] + 0.5)
            )
            denominator = frequency + 1.5 * (1 - 0.75 + 0.75 * length / average_length)
            score += inverse_frequency * frequency * 2.5 / denominator
        chunk_scores[chunk_id] = max(chunk_scores.get(chunk_id, 0.0), score)
        if row is not None and isinstance(row.get("label"), str):
            key = (chunk_id, row["label"])
            row_scores[key] = max(row_scores.get(key, 0.0), score)
    return chunk_scores, row_scores


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise RetrievalError(f"Embedding dimension mismatch: query={len(left)}, chunk={len(right)}.")
    try:
        left_values = [float(value) for value in left]
        right_values = [float(value) for value in right]
    except (TypeError, ValueError) as error:
        raise RetrievalError("Embedding vectors must contain numeric values.") from error

    left_norm = math.sqrt(sum(value * value for value in left_values))
    right_norm = math.sqrt(sum(value * value for value in right_values))
    if not left_norm or not right_norm:
        return 0.0
    return sum(a * b for a, b in zip(left_values, right_values)) / (left_norm * right_norm)


def rank_chunks(
    rows: list[dict[str, Any]],
    query_embedding: list[float],
    keywords: list[str],
    *,
    top_k: int,
    rrf_k: int,
    vector_weight: float,
    keyword_weight: float,
) -> list[dict[str, Any]]:
    unique_rows: dict[str, dict[str, Any]] = {}
    for row in rows:
        chunk_id = row.get("chunk_id")
        if chunk_id is not None:
            unique_rows.setdefault(str(chunk_id), row)

    vector_scores: dict[str, float] = {}
    keyword_scores: dict[str, int] = {}
    structured_row_scores: dict[str, int] = {}
    matched_rows: dict[str, list[dict[str, Any]]] = {}
    expanded_keywords = _expanded_keywords(keywords)
    row_data: dict[str, tuple[list[dict[str, Any]], list[str]]] = {}
    bm25_corpus: list[tuple[str, dict[str, Any] | None, list[str]]] = []
    query_terms = list(dict.fromkeys(token for keyword in expanded_keywords for token in _tokens(keyword)))
    for chunk_id, row in unique_rows.items():
        chunk_embedding = row.get("embedding")
        if isinstance(chunk_embedding, (list, tuple)) and chunk_embedding:
            vector_scores[chunk_id] = cosine_similarity(query_embedding, list(chunk_embedding))

        table_rows, table_header = _structured_table_rows(row, chunk_id)
        row_data[chunk_id] = (table_rows, table_header)
        if table_rows:
            for table_row in table_rows:
                label = table_row.get("label")
                cells = table_row.get("cells")
                code = table_row.get("code")
                row_text = " ".join(
                    [label if isinstance(label, str) else "", str(code or "")]
                    + ([cell for cell in cells if isinstance(cell, str)] if isinstance(cells, list) else [])
                )
                bm25_corpus.append((chunk_id, table_row, _tokens(row_text)))
        else:
            content = " ".join(
                value for value in (row.get("text"), row.get("table_description"))
                if isinstance(value, str)
            )
            bm25_corpus.append((chunk_id, None, _tokens(content)))

    bm25_scores, bm25_row_scores = _bm25_scores(bm25_corpus, query_terms)
    for chunk_id, row in unique_rows.items():
        searchable_text = _normalize_search_text(" ".join(
            value for value in (row.get("text"), row.get("table_description")) if isinstance(value, str)
        ))
        keyword_score = sum(
            1 for keyword in expanded_keywords
            if _normalize_search_text(keyword) in searchable_text
        )
        table_rows, table_header = row_data[chunk_id]
        row_matches = _matched_table_rows(table_rows, table_header, expanded_keywords)
        if row_matches:
            matched_rows[chunk_id] = row_matches
            structured_row_scores[chunk_id] = sum(
                len(match["matched_keywords"]) for match in row_matches
            )
            for match in row_matches:
                match["bm25_score"] = bm25_row_scores.get((chunk_id, match["label"]), 0.0)
        keyword_score += structured_row_scores.get(chunk_id, 0)
        if keyword_score or bm25_scores.get(chunk_id, 0.0) > 0:
            keyword_scores[chunk_id] = keyword_score

    vector_order = sorted(vector_scores, key=vector_scores.get, reverse=True)
    keyword_order = sorted(
        keyword_scores,
        key=lambda chunk_id: (
            structured_row_scores.get(chunk_id, 0),
            bm25_scores.get(chunk_id, 0.0),
            keyword_scores[chunk_id],
            vector_scores.get(chunk_id, -1.0),
        ),
        reverse=True,
    )
    vector_ranks = {chunk_id: rank for rank, chunk_id in enumerate(vector_order, start=1)}
    keyword_ranks = {chunk_id: rank for rank, chunk_id in enumerate(keyword_order, start=1)}

    fused = []
    for chunk_id in set(vector_ranks) | set(keyword_ranks):
        row = unique_rows[chunk_id]
        fusion_score = (
            vector_weight / (rrf_k + vector_ranks[chunk_id]) if chunk_id in vector_ranks else 0.0
        ) + (
            keyword_weight / (rrf_k + keyword_ranks[chunk_id]) if chunk_id in keyword_ranks else 0.0
        )
        chunk_type = row.get("chunk_type")
        fused.append(
            {
                "document_id": row.get("document_id"),
                "source": row.get("source"),
                "company_code": row.get("company_code"),
                "company_name": row.get("company_name"),
                "report_year": row.get("report_year"),
                "reporting_period": row.get("reporting_period"),
                "report_type": row.get("report_type"),
                "chunk_id": chunk_id,
                "type": chunk_type,
                "text": row.get("text"),
                "table_description": row.get("table_description") if chunk_type == "table" else None,
                "table_unit": row.get("table_unit") if chunk_type == "table" else None,
                "table_header": _parse_json_property(
                    row.get("table_header_json"), property_name="table_header_json", chunk_id=chunk_id
                ),
                "matched_table_rows": matched_rows.get(chunk_id, []),
                "structured_row_score": structured_row_scores.get(chunk_id, 0),
                "bm25_score": bm25_scores.get(chunk_id, 0.0),
                "section_title": row.get("section_title"),
                "subsection_title": row.get("subsection_title"),
                "page_start": row.get("page_start"),
                "page_end": row.get("page_end"),
                "vector_score": vector_scores.get(chunk_id),
                "vector_rank": vector_ranks.get(chunk_id),
                "keyword_score": keyword_scores.get(chunk_id, 0),
                "keyword_rank": keyword_ranks.get(chunk_id),
                "rrf_score": fusion_score,
            }
        )

    fused.sort(
        key=lambda item: (
            item["structured_row_score"] > 0,
            item["structured_row_score"],
            item["rrf_score"],
            item["vector_score"] if item["vector_score"] is not None else -1.0,
            item["keyword_score"],
            item["chunk_id"],
        ),
        reverse=True,
    )
    return fused[:top_k]
