"""Public agent APIs used by the financial-report pipeline."""

from __future__ import annotations

from typing import Any


__all__ = [
    "MetadataExtractionError",
    "QueryExpansionError",
    "RetrievalError",
    "ReviewerAgentError",
    "SolvingAgentError",
    "extract_metadata",
    "expand_query",
    "review_financial_answer",
    "retrieve",
    "retrieve_entity_plan",
    "solve_financial_question",
]


def __getattr__(name: str) -> Any:
    if name in {"QueryExpansionError", "expand_query"}:
        from agents.expansion.agent import QueryExpansionError, expand_query

        return {"QueryExpansionError": QueryExpansionError, "expand_query": expand_query}[name]
    if name in {"MetadataExtractionError", "extract_metadata"}:
        from agents.metadata.agent import MetadataExtractionError, extract_metadata

        return {
            "MetadataExtractionError": MetadataExtractionError,
            "extract_metadata": extract_metadata,
        }[name]
    if name in {"RetrievalError", "retrieve", "retrieve_entity_plan"}:
        from agents.retrieval.agent import RetrievalError, retrieve, retrieve_entity_plan

        return {
            "RetrievalError": RetrievalError,
            "retrieve": retrieve,
            "retrieve_entity_plan": retrieve_entity_plan,
        }[name]
    if name in {"ReviewerAgentError", "review_financial_answer"}:
        from agents.reviewer.agent import ReviewerAgentError, review_financial_answer

        return {
            "ReviewerAgentError": ReviewerAgentError,
            "review_financial_answer": review_financial_answer,
        }[name]
    if name in {"SolvingAgentError", "solve_financial_question"}:
        from agents.solving.agent import SolvingAgentError, solve_financial_question

        return {
            "SolvingAgentError": SolvingAgentError,
            "solve_financial_question": solve_financial_question,
        }[name]
    raise AttributeError(f"module 'agents' has no attribute {name!r}")
