"""Offline tests for the retrieval agent."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch


TEST_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TEST_DIR))

from agents.retrieval.agent import retrieve


class FakeSession:
    def __init__(self, driver: "FakeDriver") -> None:
        self.driver = driver

    def __enter__(self) -> "FakeSession":
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def run(self, query: str, **parameters: object) -> list[dict[str, object]]:
        self.driver.query = query
        self.driver.parameters = parameters
        return self.driver.rows


class FakeDriver:
    def __init__(self, rows: list[dict[str, object]]) -> None:
        self.rows = rows
        self.query = ""
        self.parameters: dict[str, object] = {}

    def session(self, *, database: str) -> FakeSession:
        self.database = database
        return FakeSession(self)


def make_entity(
    *,
    need_calculate: bool,
    semantic_query: str = "Doanh thu thuần trong báo cáo tài chính",
    keywords: list[str] | None = None,
) -> dict[str, object]:
    keywords = keywords or ["doanh thu thuần"]
    return {
        "company_code": "AAA",
        "company_name": "Company AAA",
        "report_year": 2025,
        "reporting_period": "cả năm",
        "report_type": "hợp nhất",
        "key": {
            "semantic_query": semantic_query,
            "keywords": keywords,
        },
        "need_calculate": need_calculate,
    }


def make_row(
    *,
    chunk_id: str,
    chunk_type: str,
    text: str,
    embedding: list[float],
    table_description: str | None = None,
    table_unit: str | None = None,
) -> dict[str, object]:
    return {
        "document_id": "doc-aaa-2025",
        "source": "AAA_2025.txt",
        "company_code": "AAA",
        "company_name": "Company AAA",
        "report_year": 2025,
        "reporting_period": "cả năm",
        "report_type": "hợp nhất",
        "section_title": "Báo cáo kết quả hoạt động kinh doanh",
        "subsection_title": None,
        "chunk_id": chunk_id,
        "chunk_type": chunk_type,
        "text": text,
        "table_description": table_description,
        "table_unit": table_unit,
        "page_start": 10,
        "page_end": 11,
        "embedding": embedding,
    }


class RetrievalAgentTests(unittest.TestCase):
    @patch("agents.retrieval.agent.create_embeddings", return_value=([[1.0, 0.0]], {"model": "test"}))
    def test_calculate_filters_to_tables_and_returns_source_table(self, create_embeddings: object) -> None:
        raw_table = "<table><tr><td>Doanh thu thuần</td><td>125</td></tr></table>"
        driver = FakeDriver(
            [
                make_row(
                    chunk_id="table-1",
                    chunk_type="table",
                    text=raw_table,
                    embedding=[1.0, 0.0],
                    table_description="Bảng doanh thu thuần theo năm",
                    table_unit="Triệu VND",
                ),
                make_row(
                    chunk_id="text-1",
                    chunk_type="text",
                    text="Doanh thu được ghi nhận theo chuẩn mực kế toán.",
                    embedding=[1.0, 0.0],
                ),
            ]
        )
        expansion = {
            "intent": "calculate",
            "entities": [make_entity(need_calculate=True)],
            "direct_response": None,
        }

        result = retrieve(expansion, driver=driver, database="neo4j")

        self.assertEqual(driver.parameters["company_code"], "AAA")
        self.assertEqual(driver.parameters["report_year"], 2025)
        self.assertEqual(driver.parameters["required_chunk_type"], "table")
        self.assertIn("d.report_year = $report_year", driver.query)
        self.assertEqual(len(result["results"][0]["chunks"]), 1)
        chunk = result["results"][0]["chunks"][0]
        self.assertEqual(chunk["text"], raw_table)
        self.assertEqual(chunk["table_description"], "Bảng doanh thu thuần theo năm")
        self.assertEqual(chunk["table_unit"], "Triệu VND")
        create_embeddings.assert_called_once()

    @patch("agents.retrieval.agent.create_embeddings", return_value=([[1.0, 0.0]], {"model": "test"}))
    def test_text_policy_search_returns_original_plain_text_without_table_fields(self, _: object) -> None:
        raw_text = "  Nội dung gốc của chunk, giữ nguyên khoảng trắng.  "
        driver = FakeDriver(
            [
                make_row(
                    chunk_id="text-1",
                    chunk_type="text",
                    text=raw_text,
                    embedding=[1.0, 0.0],
                )
            ]
        )
        expansion = {
            "intent": "search",
            "entities": [
                make_entity(
                    need_calculate=False,
                    semantic_query="chính sách ghi nhận doanh thu",
                    keywords=["chính sách", "ghi nhận doanh thu"],
                )
            ],
            "direct_response": None,
        }

        result = retrieve(expansion, driver=driver, database="neo4j")

        chunk = result["results"][0]["chunks"][0]
        self.assertIsNone(driver.parameters["required_chunk_type"])
        self.assertEqual(chunk["text"], raw_text)
        self.assertIsNone(chunk["table_description"])
        self.assertIsNone(chunk["table_unit"])

    @patch("agents.retrieval.agent.create_embeddings", return_value=([[1.0, 0.0]], {"model": "test"}))
    def test_search_financial_value_defaults_to_table_chunks(self, _: object) -> None:
        raw_table = "<table><tr><td>Doanh thu thuần</td><td>125</td></tr></table>"
        driver = FakeDriver(
            [
                make_row(
                    chunk_id="table-1",
                    chunk_type="table",
                    text=raw_table,
                    embedding=[1.0, 0.0],
                    table_description="Bảng doanh thu thuần",
                    table_unit="Triệu VND",
                ),
                make_row(
                    chunk_id="text-1",
                    chunk_type="text",
                    text="Chính sách ghi nhận doanh thu.",
                    embedding=[1.0, 0.0],
                ),
            ]
        )
        expansion = {
            "intent": "search",
            "entities": [make_entity(need_calculate=False)],
            "direct_response": None,
        }

        result = retrieve(expansion, driver=driver, database="neo4j")

        self.assertEqual(driver.parameters["required_chunk_type"], "table")
        self.assertEqual(len(result["results"][0]["chunks"]), 1)
        self.assertEqual(result["results"][0]["chunks"][0]["type"], "table")

    @patch("agents.retrieval.agent.create_embeddings", return_value=([[1.0, 0.0]], {"model": "test"}))
    def test_rrf_combines_vector_and_keyword_rankings(self, _: object) -> None:
        driver = FakeDriver(
            [
                make_row(
                    chunk_id="vector-match",
                    chunk_type="table",
                    text="Text about other accounts.",
                    embedding=[1.0, 0.0],
                ),
                make_row(
                    chunk_id="hybrid-match",
                    chunk_type="table",
                    text="Doanh thu thuần trong kỳ.",
                    embedding=[0.8, 0.6],
                ),
            ]
        )
        expansion = {
            "intent": "search",
            "entities": [make_entity(need_calculate=False)],
            "direct_response": None,
        }

        result = retrieve(expansion, driver=driver, database="neo4j")

        ranked = result["results"][0]["chunks"]
        self.assertEqual(ranked[0]["chunk_id"], "hybrid-match")
        self.assertEqual(ranked[0]["keyword_score"], 1)
        self.assertGreater(ranked[0]["rrf_score"], ranked[1]["rrf_score"])

    @patch("agents.retrieval.agent.create_embeddings")
    def test_other_returns_direct_response_without_embedding_or_database(self, create_embeddings: object) -> None:
        result = retrieve(
            {"intent": "other", "entities": [], "direct_response": "Xin chào!"}
        )

        self.assertEqual(result, {"intent": "other", "direct_response": "Xin chào!", "results": []})
        create_embeddings.assert_not_called()


if __name__ == "__main__":
    unittest.main()
