"""Pure ranking helpers: cosine similarity, keyword match and weighted RRF fusion."""

from __future__ import annotations

import math
from typing import Any

from langgraph_agents.retrieval.errors import RetrievalError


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
    for chunk_id, row in unique_rows.items():
        chunk_embedding = row.get("embedding")
        if isinstance(chunk_embedding, (list, tuple)) and chunk_embedding:
            vector_scores[chunk_id] = cosine_similarity(query_embedding, list(chunk_embedding))

        searchable_text = " ".join(
            value for value in (row.get("text"), row.get("table_description")) if isinstance(value, str)
        ).casefold()
        keyword_score = sum(1 for keyword in keywords if keyword.casefold() in searchable_text)
        if keyword_score:
            keyword_scores[chunk_id] = keyword_score

    vector_order = sorted(vector_scores, key=vector_scores.get, reverse=True)
    keyword_order = sorted(
        keyword_scores,
        key=lambda chunk_id: (keyword_scores[chunk_id], vector_scores.get(chunk_id, -1.0)),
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
            item["rrf_score"],
            item["vector_score"] if item["vector_score"] is not None else -1.0,
            item["keyword_score"],
            item["chunk_id"],
        ),
        reverse=True,
    )
    return fused[:top_k]
