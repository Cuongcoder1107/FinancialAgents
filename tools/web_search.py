"""External web-search tools for metadata extraction."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


LOGGER = logging.getLogger(__name__)
PROJECT_DIR = Path(__file__).resolve().parents[2]
TAVILY_SEARCH_URL = "https://api.tavily.com/search"


class TavilyStockSymbolSearchError(RuntimeError):
    """Raised when Tavily stock-symbol search fails."""


def _load_dotenv() -> None:
    dotenv_path = PROJECT_DIR / ".env"
    if not dotenv_path.exists():
        LOGGER.warning("[tavily-stock-search] .env not found: %s", dotenv_path)
        return

    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        os.environ.setdefault(name.strip(), value.strip().strip("\"'"))


def search_stock_symbol_candidates(
    company_name: str,
    max_results: int = 5,
) -> list[dict[str, Any]]:
    """Search Tavily for stock-symbol evidence about a company."""

    normalized_name = company_name.strip()
    if not normalized_name:
        LOGGER.info("[tavily-stock-search] Empty company name; returning no candidates")
        return []

    _load_dotenv()
    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        raise TavilyStockSymbolSearchError("TAVILY_API_KEY is not configured in the project .env.")

    query = (
        f'"{normalized_name}" mÃ£ chá»©ng khoÃ¡n OR stock symbol OR ticker '
        "site:cafef.vn OR site:finance.vietstock.vn OR site:hnx.vn OR site:hsx.vn"
    )
    payload = {
        "query": query,
        "topic": "general",
        "search_depth": "advanced",
        "max_results": max_results,
        "include_answer": False,
        "include_raw_content": False,
    }
    request = Request(
        TAVILY_SEARCH_URL,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urlopen(request, timeout=60) as response:
            response_data = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        raise TavilyStockSymbolSearchError(f"Tavily HTTP {error.code}: {details}") from error
    except URLError as error:
        raise TavilyStockSymbolSearchError(f"Tavily network error: {error.reason}") from error
    except json.JSONDecodeError as error:
        raise TavilyStockSymbolSearchError("Tavily returned invalid JSON.") from error

    results = response_data.get("results", [])
    if not isinstance(results, list):
        raise TavilyStockSymbolSearchError("Tavily response has invalid 'results' shape.")

    candidates = []
    for result in results[:max_results]:
        if not isinstance(result, dict):
            continue
        candidates.append(
            {
                "title": result.get("title"),
                "url": result.get("url"),
                "content": result.get("content"),
                "score": result.get("score"),
            }
        )
    return candidates

