"""API tests for the FastAPI application."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient


TEST_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TEST_DIR))

from app.main import app


class AppApiTests(unittest.TestCase):
    def test_health(self) -> None:
        client = TestClient(app)

        response = client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")

    def test_agent_routes_are_registered(self) -> None:
        paths = {route.path for route in app.routes}

        self.assertIn("/agents/metadata", paths)
        self.assertIn("/agents/expansion", paths)
        self.assertIn("/agents/retrieval", paths)
        self.assertIn("/agents/solving", paths)
        self.assertIn("/agents/reviewer", paths)
        self.assertIn("/pipeline/expansion-retrieval", paths)
        self.assertIn("/pipeline/expansion-retrieval-solving", paths)
        self.assertIn("/workflow/query", paths)

    @patch("app.main.expand_query", return_value={"intent": "other", "entities": [], "direct_response": "ok"})
    def test_expansion_endpoint_uses_agent_api(self, expand_query: object) -> None:
        client = TestClient(app)

        response = client.post("/agents/expansion", json={"question": "Doanh thu Nhựa An Phát Xanh"})

        self.assertEqual(response.status_code, 200)
        expand_query.assert_called_once_with("Doanh thu Nhựa An Phát Xanh")

    @patch("app.main.extract_metadata", return_value={"report_year": 2025})
    def test_metadata_agent_endpoint(self, extract_metadata: object) -> None:
        client = TestClient(app)

        response = client.post(
            "/agents/metadata",
            json={"report_text": "Báo cáo tài chính năm 2025", "source_name": "AAA.txt"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["report_year"], 2025)
        extract_metadata.assert_called_once()

    @patch("app.main.solve_financial_question", return_value={"status": "needs_data"})
    def test_solving_agent_endpoint(self, solve_financial_question: object) -> None:
        client = TestClient(app)

        response = client.post(
            "/agents/solving",
            json={"question": "Tính ROA", "evidence": []},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "needs_data")
        solve_financial_question.assert_called_once()

    @patch("app.main.review_financial_answer", return_value={"verdict": "accept", "findings": []})
    def test_reviewer_agent_endpoint(self, review_financial_answer: object) -> None:
        client = TestClient(app)

        response = client.post(
            "/agents/reviewer",
            json={
                "question": "Doanh thu AAA?",
                "answer": {"status": "calculated"},
                "evidence": [{"evidence_id": "ev-1", "raw_text": "Doanh thu là 100"}],
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["verdict"], "accept")
        review_financial_answer.assert_called_once()

    @patch(
        "app.main.run_financial_workflow",
        return_value={
            "session_id": "session-1",
            "thread_id": "thread-1",
            "status": "completed",
            "final_answer": "Doanh thu thuần: 100 tỷ đồng.",
            "current_node": "finalize",
            "evidence_ids": ["ev-1"],
            "calculation_ids": ["calc-1"],
            "review_ids": ["review-1"],
            "agent_run_ids": ["run-1", "run-2"],
        },
    )
    def test_workflow_query_response_contract(self, run_financial_workflow: object) -> None:
        client = TestClient(app)

        response = client.post(
            "/workflow/query",
            json={
                "question": "Doanh thu AAA năm 2025 là bao nhiêu?",
                "thread_id": "thread-1",
                "top_k": 3,
            },
        )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["session_id"], "session-1")
        self.assertEqual(body["status"], "completed")
        self.assertEqual(body["evidence_ids"], ["ev-1"])
        run_financial_workflow.assert_called_once()


if __name__ == "__main__":
    unittest.main()
