"""Retrieve report chunks for validated query-expansion output."""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any, Callable


PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR))

from agents.retrieval.schema import (
    QUERY_ENTITY_REQUIRED_KEYS,
    QUERY_KEY_REQUIRED_KEYS,
    QUERY_REQUIRED_KEYS,
    VALID_PERIODS,
    VALID_QUERY_INTENTS,
    VALID_REPORT_TYPES,
)
from agents.shared.schema import normalize_report_type, normalize_reporting_period
from skills.retrieval_ranking_policy import (
    DEFAULT_KEYWORD_WEIGHT,
    DEFAULT_RRF_K,
    DEFAULT_VECTOR_WEIGHT,
)
from skills.financial_chunk_policy import infer_required_chunk_type
from agents.shared.embedding_client import EmbeddingClientError, create_embeddings
from tools.chunk_retrieval import RetrievalError, connect_neo4j, query_entity_chunks


LOGGER = logging.getLogger(__name__)
EmbeddingProvider = Callable[[list[str]], tuple[list[list[float]], dict[str, Any]]]
ChunkProvider = Callable[[dict[str, Any]], list[dict[str, Any]]]


def _validate_expansion(expansion: Any) -> dict[str, Any]:
    if not isinstance(expansion, dict):
        raise RetrievalError("Expansion output must be an object.")

    optional_expansion_keys = {"entity_plans"}
    missing = QUERY_REQUIRED_KEYS - set(expansion)
    unknown = set(expansion) - (QUERY_REQUIRED_KEYS | optional_expansion_keys)
    if missing or unknown:
        raise RetrievalError(f"Invalid expansion keys. Missing={missing}, unknown={unknown}")

    intent = expansion["intent"]
    entities = expansion["entities"]
    direct_response = expansion["direct_response"]
    if intent not in VALID_QUERY_INTENTS:
        raise RetrievalError(f"Invalid intent: {intent!r}")
    if not isinstance(entities, list):
        raise RetrievalError("Expansion entities must be a list.")

    if intent == "other":
        if entities:
            raise RetrievalError("Entities must be empty for intent=other.")
        if not isinstance(direct_response, str) or not direct_response.strip():
            raise RetrievalError("direct_response must be non-empty for intent=other.")
        return expansion

    if direct_response is not None:
        raise RetrievalError("direct_response must be null for search and calculate intents.")

    for index, entity in enumerate(entities):
        if not isinstance(entity, dict):
            raise RetrievalError(f"entities[{index}] must be an object.")
        missing = QUERY_ENTITY_REQUIRED_KEYS - set(entity)
        unknown = set(entity) - QUERY_ENTITY_REQUIRED_KEYS
        if missing or unknown:
            raise RetrievalError(
                f"Invalid entity keys at index {index}. Missing={missing}, unknown={unknown}"
            )

        company_code = entity["company_code"]
        company_name = entity["company_name"]
        if not company_code and not company_name:
            raise RetrievalError(f"entities[{index}] must identify a company.")
        if company_code is not None and not isinstance(company_code, str):
            raise RetrievalError(f"entities[{index}].company_code must be a string or null.")
        if company_name is not None and not isinstance(company_name, str):
            raise RetrievalError(f"entities[{index}].company_name must be a string or null.")

        report_year = entity["report_year"]
        if report_year is not None and (
            isinstance(report_year, bool)
            or not isinstance(report_year, int)
            or not 1900 <= report_year <= 2100
        ):
            raise RetrievalError(f"Invalid report_year in entities[{index}]: {report_year!r}")
        entity["reporting_period"] = normalize_reporting_period(entity["reporting_period"])
        entity["report_type"] = normalize_report_type(entity["report_type"])
        if entity["reporting_period"] is not None and entity["reporting_period"] not in VALID_PERIODS:
            raise RetrievalError(f"Invalid reporting_period in entities[{index}].")
        if entity["report_type"] is not None and entity["report_type"] not in VALID_REPORT_TYPES:
            raise RetrievalError(f"Invalid report_type in entities[{index}].")

        key = entity["key"]
        if not isinstance(key, dict):
            raise RetrievalError(f"entities[{index}].key must be an object.")
        missing = QUERY_KEY_REQUIRED_KEYS - set(key)
        unknown = set(key) - QUERY_KEY_REQUIRED_KEYS
        if missing or unknown:
            raise RetrievalError(
                f"Invalid key fields in entities[{index}]. Missing={missing}, unknown={unknown}"
            )
        if not isinstance(key["semantic_query"], str) or not key["semantic_query"].strip():
            raise RetrievalError(f"entities[{index}].key.semantic_query must be non-empty.")
        if (
            not isinstance(key["keywords"], list)
            or not key["keywords"]
            or any(not isinstance(word, str) or not word.strip() for word in key["keywords"])
        ):
            raise RetrievalError(f"entities[{index}].key.keywords must be non-empty strings.")

        need_calculate = entity["need_calculate"]
        if not isinstance(need_calculate, bool):
            raise RetrievalError(f"entities[{index}].need_calculate must be a boolean.")
        if intent == "search" and need_calculate:
            raise RetrievalError(f"entities[{index}].need_calculate must be false for intent=search.")

    return expansion


def _validate_entity_retrieval_input(request: Any) -> dict[str, Any]:
    if not isinstance(request, dict):
        raise RetrievalError("Entity retrieval input must be an object.")
    required = {"question", "entity_index", "entity", "entity_plan"}
    missing = required - set(request)
    unknown = set(request) - required
    if missing or unknown:
        raise RetrievalError(f"Invalid entity retrieval input. Missing={missing}, unknown={unknown}")

    question = request["question"]
    entity_index = request["entity_index"]
    entity = request["entity"]
    entity_plan = request["entity_plan"]
    if not isinstance(question, str) or not question.strip():
        raise RetrievalError("question must be a non-empty string.")
    if isinstance(entity_index, bool) or not isinstance(entity_index, int) or entity_index < 0:
        raise RetrievalError("entity_index must be a non-negative integer.")
    if not isinstance(entity, dict):
        raise RetrievalError("entity must be an object.")
    if not isinstance(entity_plan, dict):
        raise RetrievalError("entity_plan must be an object.")

    expansion_like = {
        "intent": entity_plan.get("intent", "search"),
        "entities": [entity],
        "direct_response": None,
    }
    validated_entity = _validate_expansion(expansion_like)["entities"][0]
    intent = entity_plan.get("intent")
    if intent not in {"search", "calculate"}:
        raise RetrievalError(f"Invalid entity_plan.intent: {intent!r}")
    if not isinstance(entity_plan.get("retrieval_plan"), dict):
        raise RetrievalError("entity_plan.retrieval_plan must be an object.")
    if intent == "calculate" and entity_plan.get("formula_plan") is not None and not isinstance(
        entity_plan.get("formula_plan"), dict
    ):
        raise RetrievalError("calculate entity_plan.formula_plan must be an object when present.")

    return {
        "question": question,
        "entity_index": entity_index,
        "entity": validated_entity,
        "entity_plan": entity_plan,
    }


def _keywords_from_values(values: Any) -> list[str]:
    if not isinstance(values, list):
        return []
    keywords = []
    seen = set()
    for value in values:
        if isinstance(value, str) and value.strip():
            normalized = value.strip()
            key = normalized.casefold()
            if key not in seen:
                seen.add(key)
                keywords.append(normalized)
    return keywords


def _make_retrieval_tasks(
    *,
    question: str,
    entity: dict[str, Any],
    entity_plan: dict[str, Any],
) -> list[dict[str, Any]]:
    retrieval_plan = entity_plan.get("retrieval_plan") or {}
    intent = entity_plan["intent"]
    required_chunk_type = retrieval_plan.get("required_chunk_type")
    if required_chunk_type not in {None, "text", "table"}:
        required_chunk_type = None
    required_chunk_type = infer_required_chunk_type(
        intent=intent,
        semantic_query=retrieval_plan.get("semantic_query") or entity.get("key", {}).get("semantic_query"),
        keywords=_keywords_from_values(retrieval_plan.get("keywords"))
        or _keywords_from_values(entity.get("key", {}).get("keywords")),
        current=required_chunk_type,
    )

    if intent == "calculate":
        formula_plan = entity_plan.get("formula_plan") or {}
        operands = formula_plan.get("operands") or []
        tasks = []
        if isinstance(operands, list):
            for operand in operands:
                if not isinstance(operand, dict):
                    continue
                operand_name = operand.get("name")
                if not isinstance(operand_name, str) or not operand_name.strip():
                    continue
                search_terms = _keywords_from_values(operand.get("search_terms"))
                description = operand.get("description")
                semantic_parts = [
                    str(description).strip() if isinstance(description, str) and description.strip() else None,
                    entity.get("company_code") or entity.get("company_name"),
                    str(entity.get("report_year")) if entity.get("report_year") is not None else None,
                ]
                semantic_query = " ".join(part for part in semantic_parts if part)
                tasks.append(
                    {
                        "purpose": "operand",
                        "operand_name": operand_name.strip(),
                        "semantic_query": semantic_query or retrieval_plan.get("semantic_query") or question,
                        "keywords": search_terms or _keywords_from_values(retrieval_plan.get("keywords")),
                        "required_chunk_type": required_chunk_type or "table",
                    }
                )
            if tasks:
                return tasks

    semantic_query = retrieval_plan.get("semantic_query") or entity.get("key", {}).get("semantic_query") or question
    keywords = _keywords_from_values(retrieval_plan.get("keywords")) or _keywords_from_values(
        entity.get("key", {}).get("keywords")
    )
    return [
        {
            "purpose": "query",
            "operand_name": None,
            "semantic_query": semantic_query,
            "keywords": keywords,
            "required_chunk_type": required_chunk_type,
        }
    ]


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise RetrievalError(
            f"Embedding dimension mismatch: query={len(left)}, chunk={len(right)}."
        )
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


def _rank_entity_chunks(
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
            vector_scores[chunk_id] = _cosine_similarity(query_embedding, list(chunk_embedding))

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

    ranked_ids = set(vector_ranks) | set(keyword_ranks)
    fused = []
    for chunk_id in ranked_ids:
        row = unique_rows[chunk_id]
        fusion_score = (
            vector_weight / (rrf_k + vector_ranks[chunk_id])
            if chunk_id in vector_ranks
            else 0.0
        ) + (
            keyword_weight / (rrf_k + keyword_ranks[chunk_id])
            if chunk_id in keyword_ranks
            else 0.0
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


def _flatten_group_chunks(evidence_groups: list[dict[str, Any]], *, top_k: int) -> list[dict[str, Any]]:
    by_chunk_id: dict[str, dict[str, Any]] = {}
    for group in evidence_groups:
        operand_name = group.get("operand_name")
        for chunk in group.get("chunks") or []:
            chunk_id = chunk.get("chunk_id")
            if not chunk_id:
                continue
            existing = by_chunk_id.get(str(chunk_id))
            if existing is None:
                merged = dict(chunk)
                merged["matched_operands"] = [operand_name] if operand_name else []
                by_chunk_id[str(chunk_id)] = merged
                continue
            existing["rrf_score"] = max(float(existing.get("rrf_score") or 0), float(chunk.get("rrf_score") or 0))
            existing["keyword_score"] = max(
                int(existing.get("keyword_score") or 0),
                int(chunk.get("keyword_score") or 0),
            )
            if operand_name and operand_name not in existing.setdefault("matched_operands", []):
                existing["matched_operands"].append(operand_name)
    chunks = list(by_chunk_id.values())
    chunks.sort(
        key=lambda item: (
            len(item.get("matched_operands") or []),
            item.get("rrf_score") or 0.0,
            item.get("keyword_score") or 0,
            item.get("chunk_id") or "",
        ),
        reverse=True,
    )
    return chunks[:top_k]


def retrieve_entity_plan(
    request: dict[str, Any],
    *,
    top_k: int = 5,
    rrf_k: int = DEFAULT_RRF_K,
    vector_weight: float = DEFAULT_VECTOR_WEIGHT,
    keyword_weight: float = DEFAULT_KEYWORD_WEIGHT,
    driver: Any | None = None,
    database: str | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    chunk_provider: ChunkProvider | None = None,
) -> dict[str, Any]:
    """Retrieve evidence groups for one entity and its plan."""

    validated = _validate_entity_retrieval_input(request)
    question = validated["question"]
    entity_index = validated["entity_index"]
    entity = validated["entity"]
    entity_plan = validated["entity_plan"]
    intent = entity_plan["intent"]
    if (
        isinstance(top_k, bool)
        or not isinstance(top_k, int)
        or top_k < 1
        or isinstance(rrf_k, bool)
        or not isinstance(rrf_k, int)
        or rrf_k < 1
    ):
        raise RetrievalError("top_k and rrf_k must be positive integers.")
    if (
        not math.isfinite(vector_weight)
        or not math.isfinite(keyword_weight)
        or vector_weight < 0
        or keyword_weight < 0
        or vector_weight + keyword_weight <= 0
    ):
        raise RetrievalError("RRF weights must be non-negative and have a positive sum.")

    tasks = _make_retrieval_tasks(question=question, entity=entity, entity_plan=entity_plan)
    embedding_provider = embedding_provider or create_embeddings
    semantic_queries = []
    for task in tasks:
        semantic_query = task["semantic_query"]
        if semantic_query not in semantic_queries:
            semantic_queries.append(semantic_query)
    try:
        embeddings, _ = embedding_provider(semantic_queries)
    except EmbeddingClientError as error:
        raise RetrievalError(f"Could not embed semantic query: {error}") from error
    if len(embeddings) != len(semantic_queries) or any(not embedding for embedding in embeddings):
        raise RetrievalError("Embedding provider did not return one non-empty vector per query.")
    query_embeddings = dict(zip(semantic_queries, embeddings))

    owns_driver = False
    if chunk_provider is None:
        owns_driver = driver is None
        if owns_driver:
            driver, configured_database = connect_neo4j()
            database = database or configured_database
        elif database is None:
            database = "neo4j"

        def chunk_provider(task_entity: dict[str, Any]) -> list[dict[str, Any]]:
            return query_entity_chunks(driver, database, task_entity)

    evidence_groups = []
    try:
        for task in tasks:
            task_entity = {
                **entity,
                "required_chunk_type": task.get("required_chunk_type"),
            }
            rows = chunk_provider(task_entity)
            chunks = _rank_entity_chunks(
                rows,
                query_embeddings[task["semantic_query"]],
                task["keywords"],
                top_k=top_k,
                rrf_k=rrf_k,
                vector_weight=vector_weight,
                keyword_weight=keyword_weight,
            )
            evidence_groups.append(
                {
                    "purpose": task["purpose"],
                    "operand_name": task["operand_name"],
                    "query": {
                        "semantic_query": task["semantic_query"],
                        "keywords": task["keywords"],
                        "required_chunk_type": task.get("required_chunk_type"),
                    },
                    "chunks": chunks,
                }
            )
    finally:
        if owns_driver:
            driver.close()

    missing_operands = [
        group["operand_name"]
        for group in evidence_groups
        if group.get("purpose") == "operand" and not group.get("chunks")
    ]
    status = "needs_evidence" if missing_operands else "retrieved"
    return {
        "entity_index": entity_index,
        "intent": intent,
        "status": status,
        "entity": entity,
        "evidence_groups": evidence_groups,
        "missing_operands": missing_operands,
        "debug": {
            "task_count": len(tasks),
            "total_chunks": sum(len(group.get("chunks") or []) for group in evidence_groups),
        },
    }


def retrieve(
    expansion_output: dict[str, Any],
    *,
    top_k: int = 5,
    rrf_k: int = DEFAULT_RRF_K,
    vector_weight: float = DEFAULT_VECTOR_WEIGHT,
    keyword_weight: float = DEFAULT_KEYWORD_WEIGHT,
    driver: Any | None = None,
    database: str | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    chunk_provider: ChunkProvider | None = None,
) -> dict[str, Any]:
    """Retrieve ranked report chunks for each atomic entity in expansion output.

    The current implementation routes each entity through ``retrieve_entity_plan``.
    The returned result keeps a flattened ``chunks`` list for existing storage
    code, and also exposes structured ``evidence_groups`` for the newer
    entity-by-entity workflow.
    """

    expansion = _validate_expansion(expansion_output)
    intent = expansion["intent"]
    if intent == "other":
        return {"intent": intent, "direct_response": expansion["direct_response"], "results": []}
    if (
        isinstance(top_k, bool)
        or not isinstance(top_k, int)
        or top_k < 1
        or isinstance(rrf_k, bool)
        or not isinstance(rrf_k, int)
        or rrf_k < 1
    ):
        raise RetrievalError("top_k and rrf_k must be positive integers.")
    if (
        not math.isfinite(vector_weight)
        or not math.isfinite(keyword_weight)
        or vector_weight < 0
        or keyword_weight < 0
        or vector_weight + keyword_weight <= 0
    ):
        raise RetrievalError("RRF weights must be non-negative and have a positive sum.")

    entities = expansion["entities"]
    if not entities:
        return {"intent": intent, "direct_response": None, "results": []}

    entity_plans = expansion.get("entity_plans") or []
    plans_by_index = {
        plan.get("entity_index"): plan
        for plan in entity_plans
        if isinstance(plan, dict) and isinstance(plan.get("entity_index"), int)
    }
    results = []
    for entity_index, entity in enumerate(entities):
        plan = plans_by_index.get(entity_index)
        if not isinstance(plan, dict):
            plan = {
                "entity_index": entity_index,
                "intent": "calculate" if entity.get("need_calculate") else "search",
                "metric_key": None,
                "formula_plan": None,
                "retrieval_plan": {
                    "semantic_query": entity["key"]["semantic_query"],
                    "keywords": entity["key"]["keywords"],
                    "required_chunk_type": "table" if entity.get("need_calculate") else None,
                },
                "reason": "Legacy Expansion output without entity_plans.",
            }
        entity_result = retrieve_entity_plan(
            {
                "question": entity["key"]["semantic_query"],
                "entity_index": entity_index,
                "entity": entity,
                "entity_plan": plan,
            },
            top_k=top_k,
            rrf_k=rrf_k,
            vector_weight=vector_weight,
            keyword_weight=keyword_weight,
            driver=driver,
            database=database,
            embedding_provider=embedding_provider,
            chunk_provider=chunk_provider,
        )
        chunks = _flatten_group_chunks(entity_result["evidence_groups"], top_k=top_k)
        results.append(
            {
                "entity_index": entity_index,
                "entity": entity,
                "status": entity_result["status"],
                "chunks": chunks,
                "evidence_groups": entity_result["evidence_groups"],
                "missing_operands": entity_result["missing_operands"],
            }
        )

    return {"intent": intent, "direct_response": None, "results": results}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--expansion-json",
        help="Validated expansion JSON. If omitted, JSON is read from stdin.",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--vector-weight", type=float, default=DEFAULT_VECTOR_WEIGHT)
    parser.add_argument("--keyword-weight", type=float, default=DEFAULT_KEYWORD_WEIGHT)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        expansion_source = args.expansion_json or sys.stdin.read()
        expansion = json.loads(expansion_source)
        result = retrieve(
            expansion,
            top_k=args.top_k,
            vector_weight=args.vector_weight,
            keyword_weight=args.keyword_weight,
        )
    except Exception as error:
        print(f"Retrieval failed: {error}", file=sys.stderr)
        return 1

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

