"""Errors raised by the Retrieval agent."""

from __future__ import annotations


class RetrievalError(RuntimeError):
    """Raised when retrieval input is invalid or a backend (embeddings, Neo4j) fails."""
