"""LLM agent for extracting financial-report metadata."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import requests

from build_graph.common.llm_client import LLMClientError, chat_json, load_dotenv
from build_graph.common.schema import normalize_report_type, normalize_reporting_period
from build_graph.parsing.metadata_schema import METADATA_REQUIRED_KEYS, VALID_PERIODS, VALID_REPORT_TYPES
from build_graph.prompts.metadata_extraction_prompt import metadata_extraction_system_prompt
from build_graph.prompts.web_stock_symbol_resolution_prompt import WEB_STOCK_SYMBOL_RESOLUTION_SYSTEM_PROMPT


PROJECT_DIR = Path(__file__).resolve().parents[2]
REQUIRED_KEYS = METADATA_REQUIRED_KEYS
WINDOW_SIZE = 1000
MAX_AGENT_ROUNDS = 4
NULL_STRINGS = {"", "null", "none", "n/a", "na", "unknown", "khÃ´ng rÃµ", "khong ro"}


TICKER_RE = re.compile(r"[A-Z0-9]{3}")
EXCHANGE_NAMES = {"HNX", "HOSE", "UPC", "OTC"}
TAVILY_URL = "https://api.tavily.com/search"


class MetadataExtractionError(RuntimeError):
    """Raised when the metadata agent cannot return valid metadata."""


def _is_valid_ticker(value: Any) -> bool:
    return isinstance(value, str) and bool(TICKER_RE.fullmatch(value)) and value not in EXCHANGE_NAMES


def search_stock_symbol_web(company_name: str, max_results: int = 5) -> list[dict[str, Any]]:
    """Search the web for the company's ticker. Returns [] when search is unavailable."""

    load_dotenv()
    api_key = os.environ.get("TAVILY_API_KEY")
    if not api_key:
        return []
    try:
        response = requests.post(
            TAVILY_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "query": f"{company_name} mã chứng khoán cổ phiếu",
                "max_results": max_results,
                "search_depth": "basic",
            },
            timeout=30,
        )
        response.raise_for_status()
        results = response.json().get("results", [])
    except (requests.RequestException, ValueError):
        return []
    return [
        {"title": r.get("title"), "url": r.get("url"), "content": (r.get("content") or "")[:500]}
        for r in results
    ]


def _normalize_null_string(value: Any) -> Any:
    if isinstance(value, str) and value.strip().lower() in NULL_STRINGS:
        return None
    return value


def _request_metadata(
    report_text: str,
    source_name: str,
    requested_fields: set[str],
    window_start: int,
) -> dict[str, Any]:
    load_dotenv()
    system_prompt = metadata_extraction_system_prompt(requested_fields)
    user_prompt = (
        f"Evidence window: characters {window_start}-{window_start + len(report_text) - 1}\n\n"
        f"REPORT TEXT:\n{report_text}"
    )
    try:
        return chat_json(
            agent="metadata",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=300,
            title="Financial report metadata agent",
        )
    except LLMClientError as error:
        raise MetadataExtractionError(str(error)) from error


def _resolve_stock_symbol_from_web(
    company_name: str,
    web_results: list[dict[str, Any]],
) -> str | None:
    """Ask the metadata model to select a stock symbol from Tavily results."""

    load_dotenv()
    user_prompt = json.dumps(
        {
            "company_name": company_name,
            "web_results": web_results,
        },
        ensure_ascii=False,
        indent=2,
    )
    try:
        result = chat_json(
            agent="metadata",
            messages=[
                {"role": "system", "content": WEB_STOCK_SYMBOL_RESOLUTION_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=120,
            title="Financial report metadata stock-symbol resolver",
        )
    except LLMClientError as error:
        raise MetadataExtractionError(str(error)) from error

    if not isinstance(result, dict) or set(result) != {"company_code", "company_name"}:
        raise MetadataExtractionError("Stock-symbol resolver response has an invalid schema.")
    company_code = result["company_code"]
    if company_code is not None and not isinstance(company_code, str):
        raise MetadataExtractionError("Resolved stock symbol must be a string or null.")
    return company_code.upper() if company_code else None


def _validate_metadata(
    metadata: dict[str, Any],
    expected_keys: set[str] | None = None,
) -> dict[str, str | int | None]:
    metadata = {key: _normalize_null_string(value) for key, value in metadata.items()}
    expected_keys = expected_keys or REQUIRED_KEYS
    missing = expected_keys - set(metadata)
    unknown = set(metadata) - REQUIRED_KEYS
    if missing or unknown:
        raise MetadataExtractionError(f"Invalid metadata keys. Missing={missing}, unknown={unknown}")

    report_type = normalize_report_type(_normalize_null_string(metadata.get("report_type")))
    reporting_period = normalize_reporting_period(_normalize_null_string(metadata.get("reporting_period")))
    metadata["report_type"] = report_type
    metadata["reporting_period"] = reporting_period
    report_year = metadata.get("report_year")
    company_name = metadata.get("company_name")
    stock_symbol = metadata.get("stock_symbol")

    if report_type is not None and report_type not in VALID_REPORT_TYPES:
        raise MetadataExtractionError(f"Invalid report_type: {report_type!r}")
    if reporting_period is not None and reporting_period not in VALID_PERIODS:
        raise MetadataExtractionError(f"Invalid reporting_period: {reporting_period!r}")
    if report_year is not None and (
        isinstance(report_year, bool) or not isinstance(report_year, int) or not 1900 <= report_year <= 2100
    ):
        raise MetadataExtractionError(f"Invalid report_year: {report_year!r}")
    if company_name is not None and not isinstance(company_name, str):
        raise MetadataExtractionError("company_name must be a string or null.")
    if stock_symbol is not None and not isinstance(stock_symbol, str):
        raise MetadataExtractionError("stock_symbol must be a string or null.")

    return {key: metadata.get(key) for key in expected_keys}


def extract_metadata(
    report_text: str,
    source_name: str = "",
    *,
    stock_symbol_web_results: list[dict[str, Any]] | None = None,
) -> dict[str, str | int | None]:
    """Use the metadata agent to extract and validate document metadata.

    External web search is owned by the caller/orchestrator. Pass Tavily or
    other web results when stock-symbol resolution should use external I/O.
    """

    metadata: dict[str, str | int | None] = {key: None for key in REQUIRED_KEYS}

    for round_number in range(MAX_AGENT_ROUNDS):
        missing_fields = {key for key, value in metadata.items() if value is None}
        if not missing_fields:
            break

        window_start = round_number * WINDOW_SIZE
        evidence_text = report_text[window_start : window_start + WINDOW_SIZE]
        if not evidence_text:
            break

        response = _request_metadata(
            evidence_text,
            source_name,
            missing_fields,
            window_start,
        )
        partial_metadata = _validate_metadata(response, missing_fields)
        for key, value in partial_metadata.items():
            if value is not None:
                metadata[key] = value

    if not _is_valid_ticker(metadata.get("stock_symbol")):
        metadata["stock_symbol"] = None

    # Web lookup is only a fallback when the report text did not yield a ticker.
    if metadata.get("company_name") and not metadata.get("stock_symbol"):
        web_results = stock_symbol_web_results or search_stock_symbol_web(str(metadata["company_name"]))
        if web_results:
            stock_symbol = _resolve_stock_symbol_from_web(str(metadata["company_name"]), web_results)
            if _is_valid_ticker(stock_symbol):
                metadata["stock_symbol"] = stock_symbol

    return _validate_metadata(metadata)

