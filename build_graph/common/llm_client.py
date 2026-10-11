"""Provider-neutral chat-completions client for agents.

The client targets OpenAI-compatible chat completion APIs. Providers can be
swapped through the project .env without changing agent code.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


PROJECT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_OPENAI_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_SHOPAIKEY_URL = "https://api.shopaikey.com/v1/chat/completions"


class LLMClientError(RuntimeError):
    """Raised when the configured LLM provider fails."""


def load_dotenv() -> None:
    dotenv_path = PROJECT_DIR / ".env"
    if not dotenv_path.exists():
        return

    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        os.environ.setdefault(name.strip(), value.strip().strip("\"'"))


def _env_first(*names: str, default: str = "") -> str:
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return default


def _provider_base_url(provider: str) -> str:
    if provider == "shopaikey":
        return DEFAULT_SHOPAIKEY_URL
    if provider == "openai":
        return DEFAULT_OPENAI_URL
    return DEFAULT_OPENROUTER_URL


def llm_config(agent: str) -> dict[str, str]:
    """Return provider config for an agent namespace.

    Generic variables:
    - LLM_PROVIDER=openrouter|openai|shopaikey|custom
    - LLM_BASE_URL=https://.../chat/completions
    - LLM_API_KEY=...
    - LLM_MODEL=...

    Agent-specific variables override the generic variables. The agent name is
    uppercased, so current namespaces use LLM_EXPANSION_MODEL,
    LLM_METADATA_MODEL, and LLM_TABLE_DESCRIPTION_MODEL. Future agents can use
    the same pattern, such as LLM_RETRIEVAL_MODEL or LLM_SOLVING_MODEL.
    Supported per-agent suffixes are PROVIDER, BASE_URL, API_KEY, MODEL,
    MAX_TOKENS, and TIMEOUT. If an agent-specific value is absent, the generic
    LLM_* value is used, followed by backward-compatible OpenRouter model vars.

    Backward-compatible OpenRouter variables are still accepted.
    """

    load_dotenv()
    agent_key = agent.upper()
    provider = _env_first(f"LLM_{agent_key}_PROVIDER", "LLM_PROVIDER", default="openrouter").lower()
    base_url = _env_first(
        f"LLM_{agent_key}_BASE_URL",
        "LLM_BASE_URL",
        "OPENAI_BASE_URL",
        default=_provider_base_url(provider),
    )
    if provider == "shopaikey":
        api_key = _env_first(f"LLM_{agent_key}_API_KEY", "LLM_API_KEY", "SHOPAIKEY_API_KEY")
    elif provider == "openai":
        api_key = _env_first(f"LLM_{agent_key}_API_KEY", "LLM_API_KEY", "OPENAI_API_KEY")
    elif provider == "openrouter":
        api_key = _env_first(f"LLM_{agent_key}_API_KEY", "LLM_API_KEY", "OPENROUTER_API_KEY")
    else:
        api_key = _env_first(
            f"LLM_{agent_key}_API_KEY",
            "LLM_API_KEY",
            "SHOPAIKEY_API_KEY",
            "OPENAI_API_KEY",
            "OPENROUTER_API_KEY",
        )
    model = _env_first(
        f"LLM_{agent_key}_MODEL",
        "LLM_MODEL",
        f"OPENROUTER_{agent_key}_MODEL",
        "OPENROUTER_MODEL",
        default="openai/gpt-4o-mini",
    )
    max_tokens = _env_first(
        f"LLM_{agent_key}_MAX_TOKENS",
        "LLM_MAX_TOKENS",
        default="400",
    )
    timeout = _env_first(
        f"LLM_{agent_key}_TIMEOUT",
        "LLM_TIMEOUT",
        default="120",
    )
    return {
        "provider": provider,
        "base_url": base_url,
        "api_key": api_key,
        "model": model,
        "max_tokens": max_tokens,
        "timeout": timeout,
    }


def chat_json(
    *,
    agent: str,
    messages: list[dict[str, str]],
    max_tokens: int | None = None,
    temperature: float = 0,
    title: str = "Financial report agent",
) -> dict[str, Any]:
    """Call the configured chat-completions provider and parse JSON content."""

    config = llm_config(agent)
    api_key = config["api_key"]
    if not api_key or api_key in {"your-shopaikey-api-key", "your-api-key", "replace-me"}:
        raise LLMClientError(
            "LLM API key is not configured. Set LLM_API_KEY or provider-specific key in the project .env."
        )

    token_budget = max_tokens if max_tokens is not None else int(config["max_tokens"])
    payload = {
        "model": config["model"],
        "messages": messages,
        "temperature": temperature,
        "max_tokens": token_budget,
        "response_format": {"type": "json_object"},
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if config["provider"] == "openrouter" or "openrouter.ai" in config["base_url"]:
        headers.update(
            {
                "HTTP-Referer": "http://localhost",
                "X-Title": title,
            }
        )

    request = Request(
        config["base_url"],
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    try:
        with urlopen(request, timeout=int(config["timeout"])) as response:
            response_data = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        raise LLMClientError(
            f"{config['provider']} HTTP {error.code}: {details}"
        ) from error
    except URLError as error:
        raise LLMClientError(f"{config['provider']} network error: {error.reason}") from error
    except json.JSONDecodeError as error:
        raise LLMClientError(f"{config['provider']} returned invalid JSON.") from error

    try:
        content = response_data["choices"][0]["message"]["content"]
        result = json.loads(content)
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
        raise LLMClientError("LLM returned an invalid JSON response shape.") from error
    if not isinstance(result, dict):
        raise LLMClientError("LLM response must be a JSON object.")
    return result

