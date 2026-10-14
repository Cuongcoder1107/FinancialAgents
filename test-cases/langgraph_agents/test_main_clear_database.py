"""Tests for the MySQL records cleanup API."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR))

from fastapi import HTTPException  # noqa: E402
from langgraph_agents.integration.answer_generation import (  # noqa: E402
    AnswerGenerationError,
    AnswerGenerationModelError,
)
from langgraph_agents.reviewer.nodes import ReviewerModelError  # noqa: E402
from langgraph_agents.reviewer.validators import ReviewerError  # noqa: E402
from main import app as app_module  # noqa: E402


class ClearMySQLRecordsApiTests(unittest.TestCase):
    def test_maps_reviewer_model_failures_to_service_unavailable(self):
        with self.assertRaises(HTTPException) as raised:
            app_module._raise_http(ReviewerModelError("reviewer provider timeout"))

        self.assertEqual(raised.exception.status_code, 503)

    def test_maps_reviewer_validation_failures_to_unprocessable_entity(self):
        with self.assertRaises(HTTPException) as raised:
            app_module._raise_http(ReviewerError("invalid reviewer schema"))

        self.assertEqual(raised.exception.status_code, 422)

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
