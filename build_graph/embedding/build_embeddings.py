"""Add retrieval text and embeddings to parser JSON outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


TEST_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TEST_DIR))

from build_graph.prompts.table_description_prompt import TABLE_DESCRIPTION_SYSTEM_PROMPT
from build_graph.common.embedding_client import EmbeddingClientError, create_embeddings, embedding_config
from build_graph.common.llm_client import LLMClientError, chat_json, llm_config


PARSING_DIR = TEST_DIR / "build_graph" / "parsing"


class TableDescriptionError(RuntimeError):
    """Raised when table description generation fails."""


def parser_json_paths() -> list[Path]:
    candidates = sorted(
        path
        for path in PARSING_DIR.rglob("*.json")
        if path.name != "structured_report.json"
    )
    if not candidates:
        raise FileNotFoundError(
            "No parser JSON found in Test/build_graph/parsing. Run the parser first."
        )
    return candidates


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stable_json_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return text_hash(payload)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def iter_chunk_contexts(document: dict[str, Any]) -> list[dict[str, Any]]:
    contexts: list[dict[str, Any]] = []
    for section in document.get("sections", []):
        if not isinstance(section, dict):
            continue
        section_context = scope_context(section)
        for chunk in section.get("chunks", []):
            if isinstance(chunk, dict):
                contexts.append(
                    {
                        "chunk": chunk,
                        "section": section_context,
                        "subsection": None,
                    }
                )
        for subsection in section.get("subsections", []):
            if not isinstance(subsection, dict):
                continue
            subsection_context = scope_context(subsection)
            for chunk in subsection.get("chunks", []):
                if isinstance(chunk, dict):
                    contexts.append(
                        {
                            "chunk": chunk,
                            "section": section_context,
                            "subsection": subsection_context,
                        }
                    )
    return contexts


def iter_chunks(document: dict[str, Any]) -> list[dict[str, Any]]:
    return [context["chunk"] for context in iter_chunk_contexts(document)]


def scope_context(scope: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": scope.get("id"),
        "title": scope.get("title"),
        "heading": scope.get("heading"),
        "page_start": scope.get("page_start"),
        "page_end": scope.get("page_end"),
    }


def compact_chunk(chunk: dict[str, Any]) -> dict[str, Any]:
    excluded = {
        "embedding",
        "embedding_model",
        "embedding_dimensions",
        "embedding_text_hash",
        "embedding_source",
        "embedding_updated_at",
        "table_description",
        "table_unit",
        "table_description_model",
        "table_description_source_hash",
        "table_description_updated_at",
    }
    return {key: value for key, value in chunk.items() if key not in excluded}


def table_description_context(
    contexts: list[dict[str, Any]],
    table_index: int,
) -> dict[str, Any]:
    context = contexts[table_index]
    start = max(0, table_index - 2)
    end = min(len(contexts), table_index + 3)
    return {
        "table_chunk": compact_chunk(context["chunk"]),
        "previous_chunks": [
            compact_chunk(item["chunk"]) for item in contexts[start:table_index]
        ],
        "next_chunks": [
            compact_chunk(item["chunk"]) for item in contexts[table_index + 1 : end]
        ],
        "subsection": context["subsection"],
        "section": context["section"],
    }


def validate_table_description(result: Any) -> dict[str, str | None]:
    if not isinstance(result, dict):
        raise TableDescriptionError("Table description response must be a JSON object.")
    if set(result) != {"table_description", "table_unit"}:
        raise TableDescriptionError("Table description response has an invalid schema.")

    description = result["table_description"]
    table_unit = result["table_unit"]
    if not isinstance(description, str) or not description.strip():
        raise TableDescriptionError("table_description must be a non-empty string.")
    if table_unit is not None and not isinstance(table_unit, str):
        raise TableDescriptionError("table_unit must be a string or null.")

    return {
        "table_description": description.strip(),
        "table_unit": table_unit.strip() if isinstance(table_unit, str) and table_unit.strip() else None,
    }


def describe_table(context: dict[str, Any]) -> tuple[dict[str, str | None], str]:
    source_hash = stable_json_hash(context)
    try:
        result = chat_json(
            agent="table_description",
            messages=[
                {"role": "system", "content": TABLE_DESCRIPTION_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(context, ensure_ascii=False, indent=2),
                },
            ],
            max_tokens=500,
            title="Financial report table description agent",
        )
    except LLMClientError as error:
        raise TableDescriptionError(str(error)) from error

    return validate_table_description(result), source_hash


def enrich_table_descriptions(document: dict[str, Any], *, force: bool = False) -> dict[str, int]:
    contexts = iter_chunk_contexts(document)
    described = 0
    skipped_existing = 0
    now = utc_now()
    description_model = llm_config("table_description")["model"]

    for index, context in enumerate(contexts):
        chunk = context["chunk"]
        if chunk.get("type") != "table":
            continue
        description_context = table_description_context(contexts, index)
        source_hash = stable_json_hash(description_context)
        if (
            not force
            and chunk.get("table_description")
            and chunk.get("table_description_source_hash") == source_hash
        ):
            skipped_existing += 1
            continue

        description, confirmed_source_hash = describe_table(description_context)
        chunk["table_description"] = description["table_description"]
        chunk["table_unit"] = description["table_unit"]
        chunk["table_description_model"] = description_model
        chunk["table_description_source_hash"] = confirmed_source_hash
        chunk["table_description_updated_at"] = now
        described += 1

    return {"tables_described": described, "tables_skipped_existing": skipped_existing}


def embedding_input(chunk: dict[str, Any]) -> tuple[str | None, str | None]:
    chunk_type = chunk.get("type")
    if chunk_type == "text":
        text = str(chunk.get("text") or "").strip()
        return (text or None), "text"
    if chunk_type == "table":
        description = str(chunk.get("table_description") or "").strip()
        return (description or None), "table_description"
    return None, None


def chunks_to_embed(document: dict[str, Any], force: bool = False) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for chunk in iter_chunks(document):
        text, source = embedding_input(chunk)
        if not text or not source:
            continue
        current_hash = text_hash(text)
        if (
            not force
            and chunk.get("embedding")
            and chunk.get("embedding_text_hash") == current_hash
            and chunk.get("embedding_source") == source
        ):
            continue
        selected.append(chunk)
    return selected


def add_embeddings_to_document(
    document: dict[str, Any],
    *,
    batch_size: int | None = None,
    force: bool = False,
) -> dict[str, int]:
    config = embedding_config()
    resolved_batch_size = batch_size or int(config["batch_size"])
    if resolved_batch_size < 1:
        raise ValueError("Embedding batch size must be greater than zero.")

    table_counts = enrich_table_descriptions(document, force=force)
    chunks = chunks_to_embed(document, force=force)
    total_to_embed = len(chunks)
    embedded = 0
    embedded_text = 0
    embedded_table = 0
    skipped_existing = 0
    now = utc_now()

    for start in range(0, len(chunks), resolved_batch_size):
        batch = chunks[start : start + resolved_batch_size]
        batch_inputs = [embedding_input(chunk) for chunk in batch]
        texts = [item[0] or "" for item in batch_inputs]
        sources = [item[1] or "" for item in batch_inputs]
        embeddings, metadata = create_embeddings(texts)
        model = metadata["model"]
        dimensions = metadata["dimensions"]
        for chunk, embedding, text, source in zip(batch, embeddings, texts, sources):
            chunk["embedding"] = embedding
            chunk["embedding_model"] = model
            chunk["embedding_dimensions"] = dimensions
            chunk["embedding_text_hash"] = text_hash(text)
            chunk["embedding_source"] = source
            chunk["embedding_updated_at"] = now
            embedded += 1
            if source == "text":
                embedded_text += 1
            elif source == "table_description":
                embedded_table += 1
        percent = (embedded / total_to_embed * 100) if total_to_embed else 100
        print(
            f"Embedding progress: {embedded}/{total_to_embed} chunks ({percent:.1f}%)",
            flush=True,
        )

    if not force:
        skipped_existing = sum(
            1
            for chunk in iter_chunks(document)
            if _has_current_embedding(chunk)
        ) - embedded
        skipped_existing = max(skipped_existing, 0)

    return {
        "embedded": embedded,
        "embedded_text": embedded_text,
        "embedded_table": embedded_table,
        "skipped_existing": skipped_existing,
        "total_chunks": len(iter_chunks(document)),
        **table_counts,
    }


def _has_current_embedding(chunk: dict[str, Any]) -> bool:
    text, source = embedding_input(chunk)
    if not text or not source:
        return False
    return (
        bool(chunk.get("embedding"))
        and chunk.get("embedding_text_hash") == text_hash(text)
        and chunk.get("embedding_source") == source
    )


def embed_parser_json(
    input_path: Path,
    output_path: Path | None = None,
    *,
    batch_size: int | None = None,
    force: bool = False,
) -> tuple[Path, dict[str, int]]:
    document = json.loads(input_path.read_text(encoding="utf-8"))
    counts = add_embeddings_to_document(document, batch_size=batch_size, force=force)
    target_path = output_path or input_path
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")
    return target_path, counts


def embed_parser_jsons(
    input_paths: list[Path],
    output_path: Path | None = None,
    *,
    batch_size: int | None = None,
    force: bool = False,
) -> list[tuple[Path, dict[str, int]]]:
    if output_path is not None and len(input_paths) > 1:
        raise ValueError("--output can only be used when embedding one parser JSON file.")
    return [
        embed_parser_json(
            input_path,
            output_path,
            batch_size=batch_size,
            force=force,
        )
        for input_path in input_paths
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, help="Parser JSON input.")
    parser.add_argument("-o", "--output", type=Path, help="Output JSON path for one input.")
    parser.add_argument("--batch-size", type=int, help="Override EMBEDDING_BATCH_SIZE.")
    parser.add_argument("--force", action="store_true", help="Regenerate existing embeddings.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_paths = [args.input] if args.input is not None else parser_json_paths()
    try:
        results = embed_parser_jsons(
            input_paths,
            args.output,
            batch_size=args.batch_size,
            force=args.force,
        )
    except (EmbeddingClientError, TableDescriptionError) as error:
        print(f"Embedding failed: {error}", file=sys.stderr)
        return 1

    for path, counts in results:
        print(
            f"Embedding output: {path} | embedded={counts['embedded']} "
            f"text={counts['embedded_text']} table={counts['embedded_table']} "
            f"tables_described={counts['tables_described']} "
            f"skipped_existing={counts['skipped_existing']} "
            f"tables_skipped_existing={counts['tables_skipped_existing']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
