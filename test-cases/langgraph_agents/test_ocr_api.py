"""Tests for the PDF OCR endpoint and page formatter."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR))

from fastapi.testclient import TestClient  # noqa: E402
from main import app as app_module  # noqa: E402


class OCRApiTests(unittest.TestCase):
    def test_format_ocr_pages_sorts_pages_and_preserves_html_tables(self):
        pages = [
            {"index": 1, "markdown": " Trang hai "},
            {"index": 0, "markdown": "<table><tr><td>Bang</td></tr></table>"},
        ]

        self.assertEqual(
            app_module.format_ocr_pages(pages),
            "===== PAGE 1 =====\n"
            "<table><tr><td>Bang</td></tr></table>\n\n"
            "===== PAGE 2 =====\n"
            "Trang hai\n",
        )

    def test_format_ocr_pages_rejects_invalid_page_data(self):
        for pages in ([], [{"index": -1, "markdown": "invalid"}]):
            with self.subTest(pages=pages), self.assertRaises(ValueError):
                app_module.format_ocr_pages(pages)

    def test_format_ocr_pages_inserts_html_table_at_its_reference(self):
        pages = [{
            "index": 0,
            "markdown": "Before\n\n[tbl-0.html](tbl-0.html)\n\nAfter",
            "tables": [{"id": "tbl-0.html", "content": "<table>\n<tr><td>10</td></tr>\n</table>"}],
        }]
        self.assertEqual(
            app_module.format_ocr_pages(pages),
            "===== PAGE 1 =====\nBefore\n\n<table> <tr><td>10</td></tr> </table>\n\nAfter\n",
        )

    def test_upload_returns_only_ordered_extraction_and_deletes_remote_file(self):
        upload_response = Mock()
        upload_response.json.return_value = {"id": "temporary-file-id"}
        ocr_response = Mock()
        ocr_response.json.return_value = {
            "pages": [
                {"index": 1, "markdown": "Trang hai"},
                {"index": 0, "markdown": "<table><tr><td>Bang</td></tr></table>"},
            ]
        }
        delete_response = Mock()

        with (
            patch.object(app_module, "load_dotenv"),
            patch.dict(os.environ, {"OCR_API_KEY": "test-key"}),
            patch.object(
                app_module.requests,
                "post",
                side_effect=[upload_response, ocr_response],
            ) as post,
            patch.object(
                app_module.requests,
                "delete",
                return_value=delete_response,
            ) as delete,
            TestClient(app_module.app) as client,
        ):
            response = client.post(
                "/documents/ocr",
                files={"file": ("sample.pdf", b"%PDF-1.4 test", "application/pdf")},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.text,
            "===== PAGE 1 =====\n"
            "<table><tr><td>Bang</td></tr></table>\n\n"
            "===== PAGE 2 =====\n"
            "Trang hai\n",
        )
        self.assertEqual(response.headers["content-type"], "text/plain; charset=utf-8")
        self.assertEqual(
            response.headers["content-disposition"],
            "attachment; filename*=UTF-8''sample_extracted.txt",
        )
        self.assertEqual(post.call_count, 2)
        self.assertEqual(post.call_args_list[1].kwargs["json"]["table_format"], "html")
        delete.assert_called_once()

    def test_upload_rejects_non_pdf_without_calling_mistral(self):
        with (
            patch.object(app_module, "load_dotenv"),
            patch.dict(os.environ, {"OCR_API_KEY": "test-key"}),
            patch.object(app_module.requests, "post") as post,
            TestClient(app_module.app) as client,
        ):
            response = client.post(
                "/documents/ocr",
                files={"file": ("sample.pdf", b"not a PDF", "application/pdf")},
            )

        self.assertEqual(response.status_code, 400)
        post.assert_not_called()


if __name__ == "__main__":
    unittest.main()
