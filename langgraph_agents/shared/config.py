"""Environment and LLM configuration shared by the LangGraph agents."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]

_DEFAULT_URLS = {
    "shopaikey": "https://api.shopaikey.com/v1/chat/completions",
    "openai": "https://api.openai.com/v1/chat/completions",
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
}


def load_dotenv() -> None:
    """Load the project-root ``.env`` into ``os.environ`` without overriding existing values."""

    dotenv_path = PROJECT_DIR / ".env"
    if not dotenv_path.exists():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        os.environ.setdefault(name.strip(), value.strip().strip("\"'"))


def _first(*names: str, default: str = "") -> str:
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return default


def neo4j_config() -> tuple[str, str, str, str]:
    """Return ``(uri, username, password, database)`` from the environment."""

    load_dotenv()
    return (
        _first("NEO4J_URI", default="bolt://localhost:7687"),
        _first("NEO4J_USERNAME", default="neo4j"),
        _first("NEO4J_PASSWORD"),
        _first("NEO4J_DATABASE", default="neo4j"),
    )


def embedding_config() -> dict[str, str]:
    """Return OpenAI-compatible embeddings config (``EMBEDDING_*`` with ``LLM_*`` fallbacks)."""

    load_dotenv()
    provider = _first("EMBEDDING_PROVIDER", "LLM_PROVIDER", default="shopaikey").lower()
    default_url = (
        "https://api.openai.com/v1/embeddings"
        if provider == "openai"
        else "https://api.shopaikey.com/v1/embeddings"
    )
    return {
        "provider": provider,
        "base_url": _first("EMBEDDING_BASE_URL", default=default_url),
        "api_key": _first(
            "EMBEDDING_API_KEY", "SHOPAIKEY_API_KEY", "OPENAI_API_KEY", "LLM_API_KEY"
        ),
        "model": _first("EMBEDDING_MODEL", default="text-embedding-ada-002"),
        "dimensions": _first("EMBEDDING_DIMENSIONS", default="1536"),
        "timeout": _first("EMBEDDING_TIMEOUT", default="120"),
    }


def llm_config(agent: str) -> dict[str, str]:
    """Return provider config; ``LLM_<AGENT>_*`` overrides the generic ``LLM_*`` values."""

    load_dotenv()
    key = agent.upper()
    provider = _first(f"LLM_{key}_PROVIDER", "LLM_PROVIDER", default="openrouter").lower()
    api_key = _first(
        f"LLM_{key}_API_KEY",
        "LLM_API_KEY",
        f"{provider.upper()}_API_KEY",
        "SHOPAIKEY_API_KEY",
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
    )
    return {
        "provider": provider,
        "base_url": _first(
            f"LLM_{key}_BASE_URL",
            "LLM_BASE_URL",
            "OPENAI_BASE_URL",
            default=_DEFAULT_URLS.get(provider, _DEFAULT_URLS["openrouter"]),
        ),
        "api_key": api_key,
        "model": _first(f"LLM_{key}_MODEL", "LLM_MODEL", default="gpt-4o-mini"),
        "max_tokens": _first(f"LLM_{key}_MAX_TOKENS", "LLM_MAX_TOKENS", default="400"),
        "timeout": _first(f"LLM_{key}_TIMEOUT", "LLM_TIMEOUT", default="120"),
    }
