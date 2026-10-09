"""Neo4j-backed company lookup tools."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any


LOGGER = logging.getLogger(__name__)
PROJECT_DIR = Path(__file__).resolve().parents[1]


class CompanySearchError(RuntimeError):
    """Raised when the Neo4j company search adapter cannot run."""


def _load_dotenv() -> None:
    dotenv_path = PROJECT_DIR / ".env"
    if not dotenv_path.exists():
        LOGGER.warning("[company-search] .env not found: %s", dotenv_path)
        return

    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        os.environ.setdefault(name.strip(), value.strip().strip("\"'"))


def _neo4j_config() -> tuple[str, str, str, str]:
    _load_dotenv()
    return (
        os.getenv("NEO4J_URI", "bolt://localhost:7687").strip(),
        os.getenv("NEO4J_USERNAME", "neo4j").strip(),
        os.getenv("NEO4J_PASSWORD", "").strip(),
        os.getenv("NEO4J_DATABASE", "neo4j").strip(),
    )


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower(), flags=re.UNICODE))


def _jaccard_similarity(left: str, right: str) -> float:
    left_tokens = _tokens(left)
    right_tokens = _tokens(right)
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def search_company_candidates(
    company_name: str,
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Return top Neo4j company candidates by token Jaccard similarity."""

    normalized_name = company_name.strip()
    if not normalized_name:
        LOGGER.info("[company-search] Empty company name; returning no candidates")
        return []

    LOGGER.info("[company-search] Searching candidates for company_name=%r", normalized_name)
    try:
        from neo4j import GraphDatabase
    except ImportError as error:
        raise CompanySearchError("Missing dependency: python -m pip install neo4j") from error

    uri, username, password, database = _neo4j_config()
    LOGGER.info("[company-search] Neo4j target: uri=%s, database=%s", uri, database)
    if not password or password == "your-neo4j-password":
        raise CompanySearchError("NEO4J_PASSWORD is not configured in the project .env.")

    query = """
    MATCH (d:Document)
    WHERE d.company_name IS NOT NULL
    RETURN DISTINCT d.company_name AS company_name,
                    d.stock_symbol AS stock_symbol
    ORDER BY company_name
    """

    driver = GraphDatabase.driver(uri, auth=(username, password))
    try:
        driver.verify_connectivity()
        with driver.session(database=database) as session:
            records = session.run(query)
            candidates = []
            for record in records:
                candidate = record.data()
                similarity = _jaccard_similarity(normalized_name, candidate["company_name"])
                if similarity > 0:
                    candidate["similarity"] = similarity
                    candidates.append(candidate)

        candidates.sort(
            key=lambda candidate: (
                candidate["similarity"],
                candidate["company_name"],
            ),
            reverse=True,
        )
        return candidates[:limit]
    except Exception as error:
        LOGGER.exception("[company-search] Neo4j search failed")
        raise CompanySearchError(f"Neo4j company search failed: {error}") from error
    finally:
        driver.close()


def search_company_by_stock_symbol(stock_symbol: str) -> dict[str, Any] | None:
    """Return one company candidate by exact stock symbol from Neo4j."""

    normalized_symbol = stock_symbol.strip().upper()
    if not normalized_symbol:
        LOGGER.info("[company-search] Empty stock symbol; returning no company")
        return None

    try:
        from neo4j import GraphDatabase
    except ImportError as error:
        raise CompanySearchError("Missing dependency: python -m pip install neo4j") from error

    uri, username, password, database = _neo4j_config()
    if not password or password == "your-neo4j-password":
        raise CompanySearchError("NEO4J_PASSWORD is not configured in the project .env.")

    query = """
    MATCH (d:Document)
    WHERE d.stock_symbol = $stock_symbol
      AND d.company_name IS NOT NULL
    RETURN d.company_name AS company_name,
           d.stock_symbol AS stock_symbol,
           count(*) AS document_count
    ORDER BY document_count DESC, company_name
    LIMIT 1
    """

    driver = GraphDatabase.driver(uri, auth=(username, password))
    try:
        driver.verify_connectivity()
        with driver.session(database=database) as session:
            record = session.run(query, stock_symbol=normalized_symbol).single()
            return record.data() if record else None
    except Exception as error:
        LOGGER.exception("[company-search] Neo4j stock-symbol search failed")
        raise CompanySearchError(f"Neo4j stock-symbol search failed: {error}") from error
    finally:
        driver.close()
