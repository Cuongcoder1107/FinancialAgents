"""Shared tools available to financial-report agents."""

from tools.calculator import SOLVING_TOOLS, SOLVING_TOOLS_BY_NAME, get_solving_tools
from tools.chunk_retrieval import (
    RetrievalError,
    connect_neo4j,
    query_document_outline,
    query_document_table_outline,
    query_entity_chunks,
    query_entity_chunks_by_source_ids,
)
from tools.company_lookup import (
    CompanySearchError,
    search_company_by_stock_symbol,
    search_company_candidates,
)
from tools.document_outline import (
    DocumentOutlineError,
    build_document_outline,
    build_document_outline_from_file,
    build_section_table_outline,
    build_section_table_outline_from_file,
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
    "DocumentOutlineError",
    "FormulaPlanError",
    "RetrievalError",
    "SOLVING_TOOLS",
    "SOLVING_TOOLS_BY_NAME",
    "TavilyStockSymbolSearchError",
    "build_document_outline",
    "build_document_outline_from_file",
    "build_section_table_outline",
    "build_section_table_outline_from_file",
    "connect_neo4j",
    "get_formula_plan",
    "get_solving_tools",
    "list_supported_metrics",
    "normalize_metric",
    "query_document_outline",
    "query_document_table_outline",
    "query_entity_chunks",
    "query_entity_chunks_by_source_ids",
    "search_company_by_stock_symbol",
    "search_company_candidates",
    "search_stock_symbol_candidates",
]
