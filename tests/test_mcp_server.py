"""Unit tests for the Qdrant Enterprise Search MCP Server (mcp_server.py)."""

import json
import unittest
from unittest.mock import MagicMock, patch

from mcp_server import get_collection_stats, ingest_pdf_docs, search_enterprise_docs


class TestMCPServer(unittest.TestCase):
    """Offline hermetic tests for MCP tools and resources."""

    def test_search_enterprise_docs_formats_results(self):
        mock_engine = MagicMock()
        mock_engine.hybrid_search.return_value = [
            {
                "title": "Rule SEC-401",
                "score": 0.92,
                "content": "Tokyo meal cap is $100/day.",
            }
        ]

        with patch(
            "hybrid_search_engine.QdrantHybridEngine", return_value=mock_engine
        ):
            output = search_enterprise_docs("Tokyo meal cap", "test_col", limit=2)

        self.assertIn("[Rule SEC-401] (score=0.92)", output)
        self.assertIn("Tokyo meal cap is $100/day.", output)
        mock_engine.hybrid_search.assert_called_once_with(
            query="Tokyo meal cap", limit=2
        )
        mock_engine.client.close.assert_called_once()

    def test_search_enterprise_docs_no_hits(self):
        mock_engine = MagicMock()
        mock_engine.hybrid_search.return_value = []

        with patch(
            "hybrid_search_engine.QdrantHybridEngine", return_value=mock_engine
        ):
            output = search_enterprise_docs("unknown query")

        self.assertEqual(output, "No matching documents found.")
        mock_engine.client.close.assert_called_once()

    def test_ingest_pdf_docs_returns_summary(self):
        mock_engine = MagicMock()

        with (
            patch(
                "hybrid_search_engine.QdrantHybridEngine", return_value=mock_engine
            ),
            patch(
                "pdf_ingestion.ingest_pdf_to_qdrant", return_value=3
            ) as mock_ingest,
        ):
            output = ingest_pdf_docs("/tmp/policy.pdf", "test_col")

        self.assertEqual(
            output, "Indexed 3 chunks/tables from '/tmp/policy.pdf' into 'test_col'."
        )
        mock_ingest.assert_called_once_with(
            pdf_path="/tmp/policy.pdf", engine=mock_engine
        )
        mock_engine.client.close.assert_called_once()

    def test_get_collection_stats_returns_json(self):
        mock_engine = MagicMock()
        mock_engine.get_telemetry.return_value = {
            "collection": "test_col",
            "total_points": 5,
        }

        with patch(
            "hybrid_search_engine.QdrantHybridEngine", return_value=mock_engine
        ):
            output = get_collection_stats("test_col")

        parsed = json.loads(output)
        self.assertEqual(parsed["collection"], "test_col")
        self.assertEqual(parsed["total_points"], 5)
        mock_engine.client.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
