"""Offline tests for the LangGraph orchestrator."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


TEST_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TEST_DIR))

from orchestrator.graph import OrchestratorDependencies, run_financial_workflow
from storage.database import connect_database
from storage.repositories import new_id


class OrchestratorGraphTests(unittest.TestCase):
    def test_calculation_workflow_persists_artifacts(self) -> None:
        session_id: str | None = None

        def expand_query(question: str) -> dict[str, object]:
            return {
                "intent": "calculate",
                "entities": [
                    {
                        "company_code": "AAA",
                        "company_name": "Company AAA",
                        "report_year": 2025,
                        "reporting_period": "cả năm",
                        "report_type": "hợp nhất",
                        "key": {
                            "semantic_query": "doanh thu thuần",
                            "keywords": ["doanh thu"],
                        },
                        "need_calculate": True,
                    }
                ],
                "direct_response": None,
            }

        def retrieve(_: dict[str, object]) -> dict[str, object]:
            return {
                "intent": "calculate",
                "direct_response": None,
                "results": [
                    {
                        "entity": {"company_code": "AAA", "report_year": 2025},
                        "chunks": [
                            {
                                "document_id": "doc-1",
                                "source": "AAA_2025.txt",
                                "company_code": "AAA",
                                "company_name": "Company AAA",
                                "report_year": 2025,
                                "reporting_period": "cả năm",
                                "report_type": "hợp nhất",
                                "chunk_id": "chunk-1",
                                "type": "table",
                                "text": "Doanh thu thuần năm 2025 là 100.",
                                "table_description": "Bảng doanh thu",
                                "table_unit": "tỷ đồng",
                                "page_start": 10,
                                "page_end": 10,
                                "rrf_score": 0.02,
                            }
                        ],
                    }
                ],
            }

        def solve_financial_question(
            question: str,
            evidence: list[dict[str, object]],
        ) -> dict[str, object]:
            self.assertEqual(len(evidence), 1)
            return {
                "status": "calculated",
                "question": question,
                "metric": "doanh thu thuần",
                "formula": "reported value",
                "tool_name": None,
                "arguments": {"net_revenue": 100},
                "result": 100,
                "result_unit": "tỷ đồng",
                "citations": [
                    {
                        "argument_name": "net_revenue",
                        "evidence_id": evidence[0]["evidence_id"],
                        "quote": "100",
                    }
                ],
                "missing_fields": [],
                "explanation": "Doanh thu thuần được lấy từ bảng.",
                "error": None,
            }

        def review_financial_answer(
            question: str,
            answer: dict[str, object],
            evidence: list[dict[str, object]],
            *,
            tool_trace: dict[str, object] | None = None,
            prior_findings: list[dict[str, object]] | None = None,
        ) -> dict[str, object]:
            self.assertEqual(answer["status"], "calculated")
            self.assertEqual(len(evidence), 1)
            return {
                "verdict": "accept",
                "findings": [],
                "approved_result_ids": list(tool_trace["calculation_ids"]),
                "summary": "Đủ căn cứ.",
            }

        deps = OrchestratorDependencies(
            expand_query=expand_query,
            retrieve=retrieve,
            solve_financial_question=solve_financial_question,
            review_financial_answer=review_financial_answer,
        )

        try:
            state = run_financial_workflow(
                "Doanh thu AAA năm 2025 là bao nhiêu?",
                thread_id=new_id("thread-test"),
                deps=deps,
            )
            session_id = state["session_id"]

            self.assertEqual(state["status"], "completed")
            self.assertIn("doanh thu thuần", state["final_answer"])
            self.assertEqual(len(state["evidence_ids"]), 1)
            self.assertEqual(len(state["calculation_ids"]), 1)
            self.assertEqual(len(state["review_ids"]), 1)

            connection = connect_database()
            try:
                cursor = connection.cursor()
                counts = {}
                for table in ["sessions", "agent_runs", "evidence", "calculations", "reviews"]:
                    cursor.execute(f"SELECT count(*) FROM {table} WHERE session_id = %s", (session_id,))
                    counts[table] = cursor.fetchone()[0]
                cursor.close()
            finally:
                connection.close()
            self.assertEqual(counts["sessions"], 1)
            self.assertEqual(counts["agent_runs"], 4)
            self.assertEqual(counts["evidence"], 1)
            self.assertEqual(counts["calculations"], 1)
            self.assertEqual(counts["reviews"], 1)
        finally:
            if session_id:
                connection = connect_database()
                try:
                    cursor = connection.cursor()
                    cursor.execute("DELETE FROM sessions WHERE session_id = %s", (session_id,))
                    connection.commit()
                    cursor.close()
                finally:
                    connection.close()


if __name__ == "__main__":
    unittest.main()
