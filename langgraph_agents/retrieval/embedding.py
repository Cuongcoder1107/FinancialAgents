"""Embeddings client (OpenAI-compatible) used to embed retrieval queries."""

from __future__ import annotations

import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from langgraph_agents.retrieval.errors import RetrievalError
from langgraph_agents.shared.config import embedding_config

_PLACEHOLDER_KEYS = {"your-shopaikey-api-key", "your-api-key", "replace-me"}


def create_embeddings(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []

    config = embedding_config()
    api_key = config["api_key"]
    if not api_key or api_key in _PLACEHOLDER_KEYS:
        raise RetrievalError("Embedding API key is not configured. Set EMBEDDING_API_KEY in .env.")

    payload: dict[str, Any] = {"model": config["model"], "input": texts, "encoding_format": "float"}
    if config["dimensions"]:
        payload["dimensions"] = int(config["dimensions"])

    request = Request(
        config["base_url"],
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": "Bearer " + api_key, "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=int(config["timeout"])) as response:
            body = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        raise RetrievalError(f"Embeddings HTTP {error.code}: {details}") from error
    except URLError as error:
        raise RetrievalError(f"Embeddings network error: {error.reason}") from error
    except json.JSONDecodeError as error:
        raise RetrievalError("Embedding provider returned invalid JSON.") from error

    try:
        data = sorted(body["data"], key=lambda item: item.get("index", 0))
        embeddings = [item["embedding"] for item in data]
    except (KeyError, TypeError) as error:
        raise RetrievalError("Embedding provider returned an invalid response shape.") from error
    if len(embeddings) != len(texts) or any(not vector for vector in embeddings):
        raise RetrievalError("Embedding provider did not return one non-empty vector per query.")
    return embeddings
