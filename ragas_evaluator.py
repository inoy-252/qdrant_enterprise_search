"""
RAGAS Automated Evaluation Suite (LLM-as-a-Judge).
Generates grounded answers from Qdrant retrieved contexts and grades them
on Faithfulness, Context Precision, and Context Recall using Gemini.
"""

import os
from typing import Any

from dotenv import load_dotenv
from google import genai
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics._context_precision import LLMContextPrecisionWithReference
from ragas.metrics._context_recall import LLMContextRecall
from ragas.metrics._faithfulness import Faithfulness

from evaluation_dataset import get_evaluation_documents, get_golden_benchmark_cases
from hybrid_search_engine import QdrantHybridEngine

load_dotenv()


def generate_rag_answer(query: str, contexts: list[str]) -> str:
    """
    Acts as the 'Student' RAG generator: answers the query using ONLY
    the retrieved context passages from Qdrant.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found in the environment or .env file.")

    client = genai.Client(api_key=api_key)
    joined_context = "\n\n".join(contexts)

    prompt = (
        "You are an enterprise assistant. Answer the question using ONLY the "
        "context below. If the context does not contain the answer, say so.\n\n"
        f"Context:\n{joined_context}\n\n"
        f"Question: {query}\n"
        "Answer:"
    )

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )
    return response.text or ""


def collect_eval_samples(
    engine: QdrantHybridEngine, top_k: int = 3
) -> EvaluationDataset:
    """
    Indexes the evaluation corpus, retrieves top-k contexts via Hybrid Search,
    generates Student answers, and packages them into a RAGAS EvaluationDataset.
    """
    docs = get_evaluation_documents()
    engine.index_batch(docs)
    cases = [c for c in get_golden_benchmark_cases() if c.expected_doc_id is not None]
    samples: list[Any] = []

    for case in cases:
        hits = engine.hybrid_search(case.query, limit=top_k)
        contexts = [f"{item['title']}: {item['content']}" for item in hits]
        answer = generate_rag_answer(case.query, contexts)

        samples.append(
            SingleTurnSample(
                user_input=case.query,
                retrieved_contexts=contexts,
                response=answer,
                reference=case.ground_truth_answer,
            )
        )
    return EvaluationDataset(samples=samples)


def run_ragas_evaluation(dataset: EvaluationDataset) -> Any:
    """
    Acts as the 'Teacher' (LLM-as-a-Judge): configures Gemini as the
    RAGAS evaluator and grades Faithfulness, Context Precision, and Context Recall.
    """
    judge_llm = LangchainLLMWrapper(
        ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
    )
    judge_embeddings = LangchainEmbeddingsWrapper(
        GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    )

    metrics = [
        Faithfulness(),
        LLMContextRecall(),
        LLMContextPrecisionWithReference(),
    ]
    return evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=judge_llm,
        embeddings=judge_embeddings,
    )


if __name__ == "__main__":
    engine = QdrantHybridEngine(collection_name="ragas_benchmark")
    try:
        print("[1/2] Generating answers from Qdrant Hybrid Search...")
        eval_dataset = collect_eval_samples(engine, top_k=3)
        print("[2/2] Grading with RAGAS (Gemini LLM-as-a-Judge)...")
        scores = run_ragas_evaluation(eval_dataset)
        print("\n" + "=" * 55)
        print("RAGAS EVALUATION REPORT CARD")
        print("=" * 55)
        print(scores)
        print("=" * 55)
    finally:
        engine.client.close()
