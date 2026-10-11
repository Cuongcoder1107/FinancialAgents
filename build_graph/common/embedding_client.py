"""Provider-neutral embeddings client for financial-report retrieval."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from build_graph.common.llm_client import load_dotenv


PROJECT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_SHOPAIKEY_EMBEDDINGS_URL = "https://api.shopaikey.com/v1/embeddings"
DEFAULT_OPENAI_EMBEDDINGS_URL = "https://api.openai.com/v1/embeddings"


class EmbeddingClientError(RuntimeError):
    """Raised when the configured embedding provider fails."""


def _env_first(*names: str, default: str = "") -> str:
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return default


def _provider_base_url(provider: str) -> str:
    if provider == "openai":
        return DEFAULT_OPENAI_EMBEDDINGS_URL
    return DEFAULT_SHOPAIKEY_EMBEDDINGS_URL


def embedding_config() -> dict[str, str]:
    """Return OpenAI-compatible embeddings config.

    Supported environment variables:
    - EMBEDDING_PROVIDER=shopaikey|openai|custom
    - EMBEDDING_BASE_URL=https://.../v1/embeddings
    - EMBEDDING_API_KEY=...
    - EMBEDDING_MODEL=text-embedding-ada-002
    - EMBEDDING_DIMENSIONS=1536
    - EMBEDDING_BATCH_SIZE=32
    - EMBEDDING_TIMEOUT=120
    """

    load_dotenv()
    provider = _env_first("EMBEDDING_PROVIDER", "LLM_PROVIDER", default="shopaikey").lower()
    base_url = _env_first(
        "EMBEDDING_BASE_URL",
        default=_provider_base_url(provider),
    )
    if provider == "openai":
        api_key = _env_first("EMBEDDING_API_KEY", "OPENAI_API_KEY", "LLM_API_KEY")
    elif provider == "shopaikey":
        api_key = _env_first("EMBEDDING_API_KEY", "SHOPAIKEY_API_KEY", "LLM_API_KEY")
    else:
        api_key = _env_first(
            "EMBEDDING_API_KEY",
            "SHOPAIKEY_API_KEY",
            "OPENAI_API_KEY",
            "LLM_API_KEY",
        )

    return {
        "provider": provider,
        "base_url": base_url,
        "api_key": api_key,
        "model": _env_first("EMBEDDING_MODEL", default="text-embedding-ada-002"),
        "dimensions": _env_first("EMBEDDING_DIMENSIONS", default="1536"),
        "batch_size": _env_first("EMBEDDING_BATCH_SIZE", default="32"),
        "timeout": _env_first("EMBEDDING_TIMEOUT", default="120"),
    }


def create_embeddings(texts: list[str]) -> tuple[list[list[float]], dict[str, Any]]:
    """Create embeddings for a batch of texts."""

    if not texts:
        return [], {"model": embedding_config()["model"], "dimensions": None}

    config = embedding_config()
    api_key = config["api_key"]
    if not api_key or api_key in {"your-shopaikey-api-key", "your-api-key", "replace-me"}:
        raise EmbeddingClientError(
            "Embedding API key is not configured. Set EMBEDDING_API_KEY or provider-specific key in the project .env."
        )

    dimensions = int(config["dimensions"]) if config["dimensions"] else None
    payload: dict[str, Any] = {
        "model": config["model"],
        "input": texts,
        "encoding_format": "float",
    }
    if dimensions:
        payload["dimensions"] = dimensions

    request = Request(
        config["base_url"],
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urlopen(request, timeout=int(config["timeout"])) as response:
            response_data = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        raise EmbeddingClientError(
            f"{config['provider']} embeddings HTTP {error.code}: {details}"
        ) from error
    except URLError as error:
        raise EmbeddingClientError(
            f"{config['provider']} embeddings network error: {error.reason}"
        ) from error
    except json.JSONDecodeError as error:
        raise EmbeddingClientError(f"{config['provider']} returned invalid JSON.") from error

    try:
        data = sorted(response_data["data"], key=lambda item: item.get("index", 0))
        embeddings = [item["embedding"] for item in data]
    except (KeyError, TypeError) as error:
        raise EmbeddingClientError("Embedding provider returned an invalid response shape.") from error

    if len(embeddings) != len(texts):
        raise EmbeddingClientError(
            f"Embedding count mismatch: expected {len(texts)}, got {len(embeddings)}."
        )

    actual_dimensions = len(embeddings[0]) if embeddings else dimensions
    return embeddings, {"model": response_data.get("model", config["model"]), "dimensions": actual_dimensions}

