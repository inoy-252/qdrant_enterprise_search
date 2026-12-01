"""
Automated Retrieval Evaluation Suite.
Benchmarks Dense (HNSW), Sparse (BM25), and Hybrid (RRF) search modes
using Hit Rate@K and Mean Reciprocal Rank (MRR).
"""

from collections import defaultdict
from typing import Any

from evaluation_dataset import get_evaluation_documents, get_golden_benchmark_cases
from hybrid_search_engine import QdrantHybridEngine


def score_single_query(
    retrieved_ids: list[int], expected_doc_id: int
) -> tuple[float, float]:
    """
    Computes (hit, reciprocal_rank) for a single query's ranked results.
    - hit: 1.0 if expected_doc_id is in retrieved_ids, else 0.0
    - reciprocal_rank: 1 / rank (1-indexed) if found, else 0.0
    """
    if expected_doc_id not in retrieved_ids:
        return 0.0, 0.0
    rank = retrieved_ids.index(expected_doc_id) + 1
    return 1.0, 1.0 / rank


def evaluate_retrieval(engine: QdrantHybridEngine, top_k: int = 3) -> dict[str, Any]:
    """
    Indexes the evaluation corpus and benchmarks dense, sparse, and hybrid
    retrieval across all positive golden test cases.
    """
    docs = get_evaluation_documents()
    engine.index_batch(docs)
    cases = [c for c in get_golden_benchmark_cases() if c.expected_doc_id is not None]

    search_modes = {
        "dense": engine.dense_search,
        "sparse": engine.sparse_search,
        "hybrid": engine.hybrid_search,
    }

    results: dict[str, Any] = {}

    for mode_name, search_fn in search_modes.items():
        all_hits: list[float] = []
        all_rr: list[float] = []
        by_type: dict[str, list[tuple[float, float]]] = defaultdict(list)

        for case in cases:
            assert case.expected_doc_id is not None
            search_results = search_fn(case.query, limit=top_k)
            retrieved_ids = [item["id"] for item in search_results]

            hit, rr = score_single_query(retrieved_ids, case.expected_doc_id)
            all_hits.append(hit)
            all_rr.append(rr)
            by_type[case.query_type].append((hit, rr))

        breakdown = {
            q_type: {
                "hit_rate": round(sum(s[0] for s in scores) / len(scores), 3),
                "mrr": round(sum(s[1] for s in scores) / len(scores), 3),
                "count": len(scores),
            }
            for q_type, scores in by_type.items()
        }

        results[mode_name] = {
            "hit_rate": round(sum(all_hits) / len(all_hits), 3),
            "mrr": round(sum(all_rr) / len(all_rr), 3),
            "total_queries": len(cases),
            "by_query_type": breakdown,
        }

    return results


def print_benchmark_report(results: dict[str, Any]) -> None:
    """Prints a formatted retrieval benchmark comparison table."""
    print("\n" + "=" * 65)
    print("RETRIEVAL BENCHMARK REPORT (Hit Rate@3 & MRR)")
    print("=" * 65)

    for mode_name, metrics in results.items():
        print(
            f"\n[{mode_name.upper()}]  "
            f"Overall Hit Rate: {metrics['hit_rate']:.1%}  |  "
            f"Overall MRR: {metrics['mrr']:.3f}  "
            f"({metrics['total_queries']} queries)"
        )
        for q_type, sub in metrics["by_query_type"].items():
            print(
                f"   - {q_type:<12} -> Hit Rate: {sub['hit_rate']:.1%} | "
                f"MRR: {sub['mrr']:.3f} ({sub['count']} queries)"
            )

    print("\n" + "=" * 65)


if __name__ == "__main__":
    engine = QdrantHybridEngine(collection_name="retrieval_benchmark")
    try:
        benchmark_results = evaluate_retrieval(engine, top_k=3)
        print_benchmark_report(benchmark_results)
    finally:
        engine.client.close()
