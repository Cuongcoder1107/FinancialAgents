"""Shared tools available to financial-report agents."""

from tools.calculator import (
    SOLVING_TOOLS,
    SOLVING_TOOLS_BY_NAME,
    get_calculator_metric_specs,
    get_solving_tools,
)
from tools.chunk_retrieval import (
    RetrievalError,
    connect_neo4j,
    query_entity_chunks,
)
from tools.company_lookup import (
    CompanySearchError,
    search_company_by_stock_symbol,
    search_company_candidates,
)
from tools.formula_plan_registry import (
    FormulaPlanError,
    get_formula_plan,
    list_supported_metrics,
    normalize_metric,
)
from tools.web_search import (
    TavilyStockSymbolSearchError,
    search_stock_symbol_candidates,
)

__all__ = [
    "CompanySearchError",
    "FormulaPlanError",
    "RetrievalError",
    "SOLVING_TOOLS",
    "SOLVING_TOOLS_BY_NAME",
    "TavilyStockSymbolSearchError",
    "connect_neo4j",
    "get_formula_plan",
    "get_calculator_metric_specs",
    "get_solving_tools",
    "list_supported_metrics",
    "normalize_metric",
    "query_entity_chunks",
    "search_company_by_stock_symbol",
    "search_company_candidates",
    "search_stock_symbol_candidates",
]
