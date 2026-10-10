"""Offline tests for the retrieval agent."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


TEST_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TEST_DIR))

from agents.retrieval.agent import retrieve
from tools.chunk_retrieval import query_document_outline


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


class OutlineSession:
    def __init__(self, driver: "OutlineDriver") -> None:
        self.driver = driver

    def __enter__(self) -> "OutlineSession":
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def run(self, query: str, **parameters: object) -> list[dict[str, object]]:
        self.driver.query = query
        self.driver.parameters = parameters
        return self.driver.rows


class OutlineDriver:
    def __init__(self, rows: list[dict[str, object]]) -> None:
        self.rows = rows
        self.query = ""
        self.parameters: dict[str, object] = {}

    def session(self, *, database: str) -> OutlineSession:
        self.database = database
        return OutlineSession(self)


class RetrievalAgentTests(unittest.TestCase):
    def test_document_outline_includes_section_tables_only(self) -> None:
        driver = OutlineDriver(
            [
                {
                    "document_id": "doc-1",
                    "source": "report.txt",
                    "company_code": "AAA",
                    "report_year": 2025,
                    "source_section_id": "section-1",
                    "section_title": "Chính sách kế toán",
                    "section_position": 1,
                    "chunk_id": "neo-text",
                    "source_chunk_id": "text-1",
                    "chunk_type": "text",
                    "preview": "Chính sách ghi nhận doanh thu.",
                    "page_start": 5,
                    "page_end": 5,
                    "chunk_position": 1,
                },
                {
                    "document_id": "doc-1",
                    "source": "report.txt",
                    "company_code": "AAA",
                    "report_year": 2025,
                    "source_section_id": "section-1",
                    "section_title": "Chính sách kế toán",
                    "section_position": 1,
                    "chunk_id": "neo-table",
                    "source_chunk_id": "table-1",
                    "chunk_type": "table",
                    "table_description": "Bảng số liệu",
                    "table_unit": "VND",
                    "page_start": 6,
                    "page_end": 6,
                    "chunk_position": 2,
                },
            ]
        )

        outline = query_document_outline(
            driver,
            "neo4j",
            {
                "company_code": "AAA",
                "company_name": None,
                "report_year": 2025,
                "reporting_period": None,
                "report_type": None,
            },
        )

        section = outline["sections"][0]
        self.assertEqual(set(section), {"id", "title", "tables"})
        self.assertEqual(section["tables"][0]["id"], "table-1")
        self.assertEqual(section["tables"][0]["type"], "table")
        self.assertIn("table_description", section["tables"][0])
        self.assertNotIn("preview", section["tables"][0])
        self.assertNotIn("unit", section["tables"][0])
        self.assertEqual(driver.parameters["company_code"], "AAA")

    def test_calculate_uses_document_outline_for_each_operand(self) -> None:
        expansion = {
            "intent": "calculate",
            "entities": [
                make_entity(
                    need_calculate=True,
                    semantic_query="Tính ROE của AAA năm 2025",
                    keywords=["lợi nhuận sau thuế", "vốn chủ sở hữu"],
                )
            ],
            "direct_response": None,
            "entity_plans": [
                {
                    "entity_index": 0,
                    "intent": "calculate",
                    "metric_key": "roe",
                    "formula_plan": {
                        "metric": "roe",
                        "tool_name": "calculate_roe",
                        "operands": [
                            {
                                "name": "net_income",
                                "description": "lợi nhuận sau thuế",
                                "search_terms": ["lợi nhuận sau thuế"],
                                "required": True,
                            },
                            {
                                "name": "beginning_equity",
                                "description": "vốn chủ sở hữu đầu kỳ",
                                "search_terms": ["vốn chủ sở hữu đầu năm"],
                                "required": True,
                            },
                            {
                                "name": "ending_equity",
                                "description": "vốn chủ sở hữu cuối kỳ",
                                "search_terms": ["vốn chủ sở hữu cuối năm"],
                                "required": True,
                            },
                        ],
                    },
                    "retrieval_plan": {
                        "semantic_query": "ROE của AAA năm 2025",
                        "keywords": ["lợi nhuận sau thuế", "vốn chủ sở hữu"],
                        "required_chunk_type": "table",
                    },
                    "reason": "ROE needs net income and equity.",
                }
            ],
        }
        outline = {
            "sections": [
                {
                    "id": "section-005",
                    "title": "BẢNG CÂN ĐỐI KẾ TOÁN HỢP NHẤT",
                    "tables": [
                        {
                            "id": "chunk-equity",
                            "description": "Bảng cân đối kế toán hợp nhất thể hiện nguồn vốn, bao gồm vốn chủ sở hữu, với số liệu cuối năm và đầu năm.",
                        }
                    ],
                },
                {
                    "id": "section-006",
                    "title": "BÁO CÁO KẾT QUẢ HOẠT ĐỘNG KINH DOANH HỢP NHẤT",
                    "tables": [
                        {
                            "id": "chunk-income",
                            "description": "Bảng báo cáo kết quả hoạt động kinh doanh, bao gồm lợi nhuận sau thuế.",
                        }
                    ],
                },
                {
                    "id": "section-028",
                    "title": "28. VỐN CHỦ SỞ HỮU",
                    "tables": [
                        {
                            "id": "chunk-equity-note",
                            "description": "Bảng chi tiết vốn góp và thặng dư vốn cổ phần.",
                        }
                    ],
                },
            ]
        }

        def selected_chunk_provider(_: dict[str, object], source_chunk_ids: list[str]) -> list[dict[str, object]]:
            rows = {
                "chunk-equity": make_row(
                    chunk_id="neo4j-equity",
                    chunk_type="table",
                    text="<table><tr><td>D. VỐN CHỦ SỞ HỮU</td><td>200</td><td>100</td></tr></table>",
                    embedding=[0.0, 1.0],
                    table_description="Nguồn vốn và vốn chủ sở hữu.",
                    table_unit="VND",
                )
                | {"source_chunk_id": "chunk-equity"},
                "chunk-income": make_row(
                    chunk_id="neo4j-income",
                    chunk_type="table",
                    text="<table><tr><td>Lợi nhuận sau thuế TNDN</td><td>10</td></tr></table>",
                    embedding=[1.0, 0.0],
                    table_description="Kết quả kinh doanh và lợi nhuận sau thuế.",
                    table_unit="VND",
                )
                | {"source_chunk_id": "chunk-income"},
            }
            return [rows[source_chunk_id] for source_chunk_id in source_chunk_ids if source_chunk_id in rows]

        result = retrieve(
            expansion,
            outline_provider=lambda _: outline,
            selected_chunk_provider=selected_chunk_provider,
        )

        groups = {
            group["operand_name"]: group
            for group in result["results"][0]["evidence_groups"]
        }
        self.assertEqual(groups["net_income"]["query"]["retrieval_strategy"], "outline")
        self.assertEqual(groups["net_income"]["query"]["selected_table_ids"], ["chunk-income"])
        self.assertEqual(groups["net_income"]["chunks"][0]["table_unit"], "VND")
        self.assertEqual(groups["beginning_equity"]["query"]["selected_table_ids"], ["chunk-equity"])
        self.assertEqual(groups["beginning_equity"]["chunks"][0]["table_unit"], "VND")
        self.assertEqual(groups["ending_equity"]["query"]["selected_table_ids"], ["chunk-equity"])
        self.assertEqual(groups["ending_equity"]["chunks"][0]["table_unit"], "VND")
        self.assertEqual(result["results"][0]["status"], "retrieved")

    def test_calculate_filters_to_tables_and_returns_source_table(self) -> None:
        raw_table = "<table><tr><td>Doanh thu thuần</td><td>125</td></tr></table>"
        selected_row = make_row(
            chunk_id="neo4j-table-1",
            chunk_type="table",
            text=raw_table,
            embedding=[1.0, 0.0],
            table_description="Bảng doanh thu thuần theo năm",
            table_unit="Triệu VND",
        ) | {"source_chunk_id": "table-1"}
        selected_ids: list[str] = []
        outline = {
            "sections": [
                {
                    "id": "section-income",
                    "title": "Báo cáo kết quả hoạt động kinh doanh",
                    "chunks": [
                        {
                            "id": "table-1",
                            "type": "table",
                            "description": "Bảng doanh thu thuần theo năm",
                        },
                        {
                            "id": "text-1",
                            "type": "text",
                            "preview": "Doanh thu được ghi nhận theo chuẩn mực kế toán.",
                        },
                    ],
                }
            ]
        }

        def selected_provider(_: dict[str, object], chunk_ids: list[str]) -> list[dict[str, object]]:
            selected_ids.extend(chunk_ids)
            return [selected_row] if "table-1" in chunk_ids else []

        expansion = {
            "intent": "calculate",
            "entities": [make_entity(need_calculate=True)],
            "direct_response": None,
        }
        result = retrieve(
            expansion,
            outline_provider=lambda _: outline,
            selected_chunk_provider=selected_provider,
        )
        self.assertEqual(selected_ids, ["table-1"])
        self.assertEqual(len(result["results"][0]["chunks"]), 1)
        chunk = result["results"][0]["chunks"][0]
        self.assertEqual(chunk["text"], raw_table)
        self.assertEqual(chunk["table_description"], "Bảng doanh thu thuần theo năm")
        self.assertEqual(chunk["table_unit"], "Triệu VND")

    def test_text_policy_search_selects_text_chunk_from_outline(self) -> None:
        raw_text = "  Nội dung gốc của chunk, giữ nguyên khoảng trắng.  "
        outline = {
            "sections": [
                {
                    "id": "section-policy",
                    "title": "Chính sách kế toán",
                    "chunks": [
                        {
                            "id": "text-1",
                            "type": "text",
                            "preview": "Chính sách ghi nhận doanh thu.",
                        }
                    ],
                }
            ]
        }
        selected_row = make_row(
            chunk_id="neo4j-text-1",
            chunk_type="text",
            text=raw_text,
            embedding=[1.0, 0.0],
        ) | {"source_chunk_id": "text-1"}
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

        result = retrieve(
            expansion,
            outline_provider=lambda _: outline,
            selected_chunk_provider=lambda _, __: [selected_row],
        )

        chunk = result["results"][0]["chunks"][0]
        self.assertEqual(
            result["results"][0]["evidence_groups"][0]["query"]["retrieval_strategy"],
            "outline",
        )
        self.assertEqual(chunk["text"], raw_text)
        self.assertIsNone(chunk["table_description"])
        self.assertIsNone(chunk["table_unit"])

    def test_search_financial_value_uses_outline_and_table_filter(self) -> None:
        raw_table = "<table><tr><td>Doanh thu thuần</td><td>125</td></tr></table>"
        outline = {
            "sections": [
                {
                    "id": "section-income",
                    "title": "Báo cáo kết quả kinh doanh",
                    "chunks": [
                        {"id": "table-1", "type": "table", "description": "Bảng doanh thu thuần"},
                        {"id": "text-1", "type": "text", "preview": "Chính sách ghi nhận doanh thu."},
                    ],
                }
            ]
        }
        selected_row = make_row(
            chunk_id="neo4j-table-1",
            chunk_type="table",
            text=raw_table,
            embedding=[1.0, 0.0],
            table_description="Bảng doanh thu thuần",
            table_unit="Triệu VND",
        ) | {"source_chunk_id": "table-1"}
        expansion = {
            "intent": "search",
            "entities": [make_entity(need_calculate=False)],
            "direct_response": None,
        }

        result = retrieve(
            expansion,
            outline_provider=lambda _: outline,
            selected_chunk_provider=lambda _, ids: [selected_row] if "table-1" in ids else [],
        )

        self.assertEqual(len(result["results"][0]["chunks"]), 1)
        self.assertEqual(result["results"][0]["chunks"][0]["type"], "table")

    def test_outline_miss_does_not_fallback_to_ranked_retrieval(self) -> None:
        expansion = {
            "intent": "search",
            "entities": [make_entity(need_calculate=False)],
            "direct_response": None,
        }
        selected_calls: list[list[str]] = []

        result = retrieve(
            expansion,
            outline_provider=lambda _: {"sections": []},
            selected_chunk_provider=lambda _, ids: selected_calls.append(ids) or [],
        )

        self.assertEqual(selected_calls, [[]])
        self.assertEqual(result["results"][0]["chunks"], [])
        self.assertEqual(result["results"][0]["status"], "needs_evidence")
        self.assertEqual(
            result["results"][0]["evidence_groups"][0]["query"]["retrieval_strategy"],
            "outline",
        )

    def test_other_returns_direct_response_without_database(self) -> None:
        result = retrieve(
            {"intent": "other", "entities": [], "direct_response": "Xin chào!"}
        )

        self.assertEqual(result, {"intent": "other", "direct_response": "Xin chào!", "results": []})


if __name__ == "__main__":
    unittest.main()
