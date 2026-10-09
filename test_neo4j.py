"""Test a local Neo4j connection using credentials from Test/.env."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def load_dotenv(path: str = ".env") -> None:
    """Load simple KEY=VALUE entries without requiring python-dotenv."""

    dotenv_path = Path(__file__).with_name(path)
    if not dotenv_path.exists():
        return

    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        os.environ.setdefault(name.strip(), value.strip().strip("\"'"))


def get_config() -> tuple[str, str, str, str]:
    load_dotenv()
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687").strip()
    username = os.getenv("NEO4J_USERNAME", "neo4j").strip()
    password = os.getenv("NEO4J_PASSWORD", "").strip()
    database = os.getenv("NEO4J_DATABASE", "neo4j").strip()
    return uri, username, password, database


def main() -> int:
    try:
        from neo4j import GraphDatabase
    except ImportError:
        print("Missing dependency: install it with 'python -m pip install neo4j'.", file=sys.stderr)
        return 2

    uri, username, password, database = get_config()
    if not password or password == "your-neo4j-password":
        print("Set NEO4J_PASSWORD in Test/.env before running this test.", file=sys.stderr)
        return 2

    driver = GraphDatabase.driver(uri, auth=(username, password))
    try:
        driver.verify_connectivity()
        with driver.session(database=database) as session:
            record = session.run(
                "RETURN 1 AS connected, $database AS database",
                database=database,
            ).single()
        print(f"Neo4j connection OK: {uri}")
        print(f"Database: {record['database']} | Query result: {record['connected']}")
        return 0
    except Exception as error:
        print(f"Neo4j connection failed: {error}", file=sys.stderr)
        return 1
    finally:
        driver.close()


if __name__ == "__main__":
    raise SystemExit(main())