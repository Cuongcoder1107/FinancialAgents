"""Tests for the MySQL records cleanup API."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from pydantic import ValidationError

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR))

from fastapi import HTTPException  # noqa: E402
from langgraph_agents.integration.answer_generation import (  # noqa: E402
    AnswerGenerationError,
    AnswerGenerationModelError,
)
from langgraph_agents.reviewer.validators import ReviewerError  # noqa: E402
from main import app as app_module  # noqa: E402


class ClearMySQLRecordsApiTests(unittest.TestCase):
    def test_maps_answer_generation_model_failures_to_service_unavailable(self):
        with self.assertRaises(HTTPException) as raised:
            app_module._raise_http(AnswerGenerationModelError("provider timeout"))

        self.assertEqual(raised.exception.status_code, 503)
        self.assertEqual(raised.exception.detail, "provider timeout")

    def test_maps_invalid_answer_generation_output_to_unprocessable_entity(self):
        with self.assertRaises(HTTPException) as raised:
            app_module._raise_http(AnswerGenerationError("invalid answer schema"))

        self.assertEqual(raised.exception.status_code, 422)
        self.assertEqual(raised.exception.detail, "invalid answer schema")

    def test_maps_reviewer_contract_errors_to_unprocessable_entity(self):
        with self.assertRaises(HTTPException) as raised:
            app_module._raise_http(ReviewerError("invalid reviewer input"))

        self.assertEqual(raised.exception.status_code, 422)
        self.assertEqual(raised.exception.detail, "invalid reviewer input")

    def test_pipeline_request_bounds_review_rounds(self):
        self.assertEqual(
            app_module.ReviewPipelineRequest(question="question").max_review_rounds,
            2,
        )
        self.assertEqual(
            app_module.ReviewPipelineRequest(
                question="question",
                max_review_rounds=5,
            ).max_review_rounds,
            5,
        )
        for invalid_rounds in (0, 6):
            with self.subTest(max_review_rounds=invalid_rounds):
                with self.assertRaises(ValidationError):
                    app_module.ReviewPipelineRequest(
                        question="question",
                        max_review_rounds=invalid_rounds,
                    )

    def test_non_review_pipeline_rejects_unused_review_configuration(self):
        with self.assertRaises(ValidationError):
            app_module.PipelineRequest(
                question="question",
                max_review_rounds=3,
            )

    def test_review_pipeline_uses_requested_round_limit(self):
        request = app_module.ReviewPipelineRequest(
            question="  question  ",
            max_review_rounds=4,
        )
        with (
            patch.object(app_module, "_expansion_retrieval_solving_graph", return_value="graph") as graph_builder,
            patch.object(app_module, "_run_graph", return_value=({"answer": "approved"}, None)) as run_graph,
        ):
            response = app_module.run_expansion_retrieval_solving(request)

        graph_builder.assert_called_once_with(4)
        self.assertEqual(
            run_graph.call_args.args,
            ("graph", {"question": "question"}, False),
        )
        self.assertEqual(response.result, {"answer": "approved"})

    def test_clears_records_and_closes_connection(self):
        connection = Mock()
        deleted_records = {"sessions": 2, "agent_runs": 4}

        with (
            patch.object(app_module, "connect_database", return_value=connection),
            patch.object(app_module.ArtifactRepository, "clear_all_data", return_value=deleted_records),
        ):
            response = app_module.clear_mysql_records(
                app_module.ClearMySQLRecordsRequest(confirm=True)
            )

        self.assertEqual(
            response,
            {
                "status": "cleared",
                "deleted_records_by_table": deleted_records,
            },
        )
        connection.close.assert_called_once_with()

    def test_requires_explicit_confirmation_before_connecting(self):
        with patch.object(app_module, "connect_database") as connect_database:
            with self.assertRaises(HTTPException) as raised:
                app_module.clear_mysql_records(
                    app_module.ClearMySQLRecordsRequest(confirm=False)
                )

        self.assertEqual(raised.exception.status_code, 400)
        connect_database.assert_not_called()

    def test_reports_database_errors_and_closes_connection(self):
        connection = Mock()

        with (
            patch.object(app_module, "connect_database", return_value=connection),
            patch.object(
                app_module.ArtifactRepository,
                "clear_all_data",
                side_effect=RuntimeError("database unavailable"),
            ),
        ):
            with self.assertRaises(HTTPException) as raised:
                app_module.clear_mysql_records(
                    app_module.ClearMySQLRecordsRequest(confirm=True)
                )

        self.assertEqual(raised.exception.status_code, 500)
        self.assertIn("database unavailable", raised.exception.detail)
        connection.close.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
