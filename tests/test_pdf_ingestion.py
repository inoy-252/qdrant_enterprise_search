"""Unit tests for PDF table and overlap chunking ingestion (pdf_ingestion.py)."""

import unittest
from unittest.mock import MagicMock, patch

from pdf_ingestion import (
    chunk_text,
    extract_pdf_chunks,
    ingest_pdf_to_qdrant,
    table_to_markdown,
)


class TestPDFIngestion(unittest.TestCase):
    """Tests Markdown table formatting, overlap chunking, and PDF extraction."""

    def test_table_to_markdown(self):
        table = [["City", "Meal Cap"], ["Tokyo", "$100"], ["London", "$120"]]
        md = table_to_markdown(table)
        self.assertIn("| City | Meal Cap |", md)
        self.assertIn("| --- | --- |", md)
        self.assertIn("| Tokyo | $100 |", md)

    def test_chunk_text_with_overlap(self):
        text = "A" * 600
        chunks = chunk_text(text, chunk_size=500, overlap=100)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(len(chunks[0]), 500)
        self.assertEqual(len(chunks[1]), 200)

    def test_extract_pdf_chunks_mocked(self):
        mock_page = MagicMock()
        mock_page.extract_tables.return_value = [[["Rule", "Cap"], ["Meals", "$75"]]]
        mock_page.extract_text.return_value = "Corporate travel policy overview."

        mock_pdf = MagicMock()
        mock_pdf.pages = [mock_page]
        mock_pdf.__enter__.return_value = mock_pdf

        with patch("pdf_ingestion.pdfplumber.open", return_value=mock_pdf):
            records = extract_pdf_chunks("policy.pdf")

        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["metadata"]["type"], "table")
        self.assertEqual(records[1]["metadata"]["type"], "text")

    def test_ingest_pdf_to_qdrant(self):
        sample_records = [{"id": 1, "title": "doc", "content": "text", "metadata": {}}]
        mock_engine = MagicMock()

        with patch("pdf_ingestion.extract_pdf_chunks", return_value=sample_records):
            count = ingest_pdf_to_qdrant("policy.pdf", mock_engine)

        self.assertEqual(count, 1)
        mock_engine.index_batch.assert_called_once_with(sample_records)

    def test_ingest_pdf_to_qdrant_empty(self):
        mock_engine = MagicMock()

        with patch("pdf_ingestion.extract_pdf_chunks", return_value=[]):
            count = ingest_pdf_to_qdrant("empty.pdf", mock_engine)

        self.assertEqual(count, 0)
        mock_engine.index_batch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
