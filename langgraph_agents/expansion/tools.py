"""LangChain tools owned by the Expansion agent.

- ``lookup_company_by_symbol`` / ``search_companies_by_name`` serve the
  company-resolution skill (``skills/company_resolution.py``).
- ``get_formula_plan_for_metric`` / ``list_supported_formula_metrics`` serve the
  entity-planning skill (``skills/entity_planning.py``).
"""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool

from langgraph_agents.expansion.company_lookup import (
    search_company_by_stock_symbol,
    search_company_candidates,
)
from langgraph_agents.expansion.formula_registry import (
    get_formula_plan,
    list_supported_metric_descriptions,
)


@tool
def lookup_company_by_symbol(stock_symbol: str) -> dict[str, Any] | None:
    """Find a company by exact stock symbol (ticker). Returns company_name and stock_symbol, or null."""

    return search_company_by_stock_symbol(stock_symbol)


@tool
def search_companies_by_name(company_name: str, limit: int = 3) -> list[dict[str, Any]]:
    """Find the closest company candidates by name. Returns company_name, stock_symbol and similarity."""

    return search_company_candidates(company_name, limit=limit)


@tool
def get_formula_plan_for_metric(metric_key: str) -> dict[str, Any]:
    """Return the deterministic formula plan (operands, search terms) for a supported metric key."""

    return get_formula_plan(metric_key)


@tool
def list_supported_formula_metrics() -> list[dict[str, str]]:
    """List supported metric keys with concise meanings for metric selection."""

    return list_supported_metric_descriptions()
