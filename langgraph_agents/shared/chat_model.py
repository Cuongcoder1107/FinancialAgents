"""LangChain chat model factory driven by the existing LLM_* environment config."""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

from langgraph_agents.shared.config import llm_config


class ChatModelConfigError(RuntimeError):
    """Raised when the chat model cannot be configured from the environment."""


_PLACEHOLDER_KEYS = {"your-shopaikey-api-key", "your-api-key", "replace-me"}


def build_chat_model(
    agent: str,
    *,
    max_tokens: int | None = None,
    json_mode: bool = True,
) -> BaseChatModel:
    """Build a ChatOpenAI client for an agent namespace (e.g. ``expansion``)."""

    config = llm_config(agent)
    api_key = config["api_key"]
    if not api_key or api_key in _PLACEHOLDER_KEYS:
        raise ChatModelConfigError(
            "LLM API key is not configured. Set LLM_API_KEY or a provider-specific key in .env."
        )

    base_url = config["base_url"].rstrip("/")
    if base_url.endswith("/chat/completions"):
        base_url = base_url[: -len("/chat/completions")]

    return ChatOpenAI(
        model=config["model"],
        api_key=api_key,
        base_url=base_url,
        temperature=0,
        max_tokens=max_tokens if max_tokens is not None else int(config["max_tokens"]),
        timeout=float(config["timeout"]),
        model_kwargs={"response_format": {"type": "json_object"}} if json_mode else {},
    )
