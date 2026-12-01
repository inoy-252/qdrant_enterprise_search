import unittest

from evaluation_dataset import (
    EvalCase,
    get_evaluation_documents,
    get_golden_benchmark_cases,
)


class TestEvaluationDataset(unittest.TestCase):
    """Validation suite for RAG benchmark golden dataset."""

    def test_evaluation_documents_schema(self):
        """Verify each document in the evaluation corpus adhers to required schema."""
        docs = get_evaluation_documents()
        self.assertGreaterEqual(len(docs), 10)
        seen_ids = set()

        for doc in docs:
            self.assertIn("id", doc)
            self.assertIn("title", doc)
            self.assertIn("content", doc)
            self.assertIn("metadata", doc)

            self.assertIsInstance(doc["id"], int)
            self.assertIsInstance(doc["title"], str)
            self.assertIsInstance(doc["content"], str)
            self.assertIsInstance(doc["metadata"], dict)

            self.assertIn("department", doc["metadata"])
            self.assertIn("tier", doc["metadata"])

            self.assertNotIn(doc["id"], seen_ids)
            seen_ids.add(doc["id"])

    def test_golden_benchmark_cases_schema(self):
        """Verify each golden test case contains valid query, ground truth, and query type."""
        cases = get_golden_benchmark_cases()
        self.assertGreaterEqual(len(cases), 10)

        for case in cases:
            self.assertIsInstance(case, EvalCase)
            self.assertTrue(len(case.query.strip()) > 0)
            self.assertTrue(len(case.ground_truth_answer.strip()) > 0)
            self.assertIn(
                case.query_type,
                ["exact_code", "semantic", "hybrid", "negative"],
            )

    def test_expected_doc_ids_referential_integrity(self):
        """Verify all positive test cases map to an existing document ID in the corpus."""
        doc_ids = {doc["id"] for doc in get_evaluation_documents()}

        for case in get_golden_benchmark_cases():
            if case.expected_doc_id is not None:
                self.assertIn(
                    case.expected_doc_id,
                    doc_ids,
                    f"Test case '{case.query}' reference nonexistent doc_id {case.expected_doc_id}",
                )

    def test_query_type_distribution(self):
        """Ensure benchmark suite contains a balanced mix of retrieval challenges."""
        query_types = {case.query_type for case in get_golden_benchmark_cases()}
        expected_types = {"exact_code", "semantic", "hybrid", "negative"}
        self.assertEqual(query_types, expected_types)


if __name__ == "__main__":
    unittest.main()
