"""Tests for MySQL artifact repositories."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


TEST_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TEST_DIR))

from storage.database import connect_database, initialize_database
from storage.repositories import ArtifactRepository, new_id


class ArtifactRepositoryTests(unittest.TestCase):
    def setUp(self) -> None:
        initialize_database()
        self.connection = connect_database()
        self.repo = ArtifactRepository(self.connection)
        self.session_ids: list[str] = []

    def tearDown(self) -> None:
        cursor = self.connection.cursor()
        try:
            for session_id in self.session_ids:
                cursor.execute("DELETE FROM sessions WHERE session_id = %s", (session_id,))
            self.connection.commit()
        finally:
            cursor.close()
            self.connection.close()

    def test_persists_workflow_artifacts(self) -> None:
        session_id = new_id("session-test")
        self.session_ids.append(session_id)
        session_id = self.repo.create_session(
            session_id=session_id,
            thread_id=new_id("thread-test"),
            user_question="Doanh thu AAA năm 2025?",
        )
        retrieval_run_id = self.repo.create_agent_run(
            session_id=session_id,
            agent_name="retrieval",
            input_payload={"intent": "search"},
        )
        retrieval_result = {
            "intent": "search",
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
                            "vector_score": 0.9,
                            "vector_rank": 1,
                            "keyword_score": 1,
                            "keyword_rank": 1,
                            "rrf_score": 0.02,
                        }
                    ],
                }
            ],
        }

        evidence_ids = self.repo.save_retrieval_result(
            session_id=session_id,
            retrieval_run_id=retrieval_run_id,
            retrieval_result=retrieval_result,
        )
        evidence = self.repo.get_evidence_by_ids(
            session_id=session_id,
            evidence_ids=evidence_ids,
        )

        self.assertEqual(len(evidence_ids), 1)
        self.assertEqual(evidence[0]["raw_text"], "Doanh thu thuần năm 2025 là 100.")
        self.assertEqual(evidence[0]["table_unit"], "tỷ đồng")

        solving_run_id = self.repo.create_agent_run(
            session_id=session_id,
            agent_name="solving",
            input_payload={"evidence_ids": evidence_ids},
        )
        calculation_id = self.repo.save_calculation(
            session_id=session_id,
            solving_run_id=solving_run_id,
            solving_output={
                "status": "calculated",
                "metric": "doanh thu thuần",
                "formula": "reported value",
                "arguments": {"net_revenue": 100},
                "result": 100,
                "result_unit": "tỷ đồng",
                "missing_fields": [],
                "citations": [
                    {
                        "argument_name": "net_revenue",
                        "evidence_id": evidence_ids[0],
                        "quote": "100",
                    }
                ],
            },
        )
        review_run_id = self.repo.create_agent_run(
            session_id=session_id,
            agent_name="reviewer",
            input_payload={"calculation_id": calculation_id},
        )
        review_id = self.repo.save_review(
            session_id=session_id,
            review_run_id=review_run_id,
            review_output={
                "verdict": "accept",
                "findings": [],
                "approved_result_ids": [calculation_id],
                "summary": "Đủ căn cứ.",
            },
        )

        self.assertTrue(calculation_id.startswith("calc-"))
        self.assertTrue(review_id.startswith("review-"))


if __name__ == "__main__":
    unittest.main()
