"""
Enterprise Evaluation Dataset & Benchmark Golden Test Set.
Defines ground-truth evaluation queries, expected document references,
and reference answers for automated RAG retrieval evaluation.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class EvalCase:
    """Represents a single benchmark evaluation sample."""
    query: str
    expected_doc_id: Optional[int]
    ground_truth_answer: str
    query_type: str  # "exact_code", "semantic", "hybrid", "negative"
    notes: str = ""


# Enterprise Knowledge Base Corpus (10 Documents)
EVALUATION_DOCUMENTS: List[Dict[str, Any]] = [
    {
        "id": 1,
        "title": "Network Gateway Troubleshooting Guide",
        "content": "For packet drops on edge proxies, inspect firewall rule ERR-NET-9002. Restart interface eth0 if latency exceeds 200ms.",
        "metadata": {"department": "infrastructure", "tier": "p1"},
    },
    {
        "id": 2,
        "title": "Corporate Travel and Airfare Expense Policy",
        "content": "Employees may claim reimbursement for economy flights booked 14 days in advance. Meals are capped at $75 per diem for domestic and $100 for international trips.",
        "metadata": {"department": "finance", "tier": "general"},
    },
    {
        "id": 3,
        "title": "Identity and Access Management SSO Protocol",
        "content": "Authentication failure SEC-AUTH-401 indicates expired SAML assertion. Reset OAuth2 tokens in enterprise security portal.",
        "metadata": {"department": "security", "tier": "p0"},
    },
    {
        "id": 4,
        "title": "Kubernetes GPU Cluster Provisioning Manual",
        "content": "Deploy NVIDIA A100 daemonsets with helm chart v3. Ensure CUDA drivers 12.4 are linked before running distributed LLM training jobs.",
        "metadata": {"department": "infrastructure", "tier": "p2"},
    },
    {
        "id": 5,
        "title": "PostgreSQL High Availability & Failover Protocol",
        "content": "In case of primary node failure ERR-DB-5003, Patroni triggers automatic failover to the replica in zone us-central1-b within 15 seconds.",
        "metadata": {"department": "data", "tier": "p0"},
    },
    {
        "id": 6,
        "title": "Employee Remote Work & Equipment Stipend",
        "content": "Full-time remote engineers are entitled to an annual home office equipment stipend of $1,000 USD, renewable every January 1st.",
        "metadata": {"department": "hr", "tier": "general"},
    },
    {
        "id": 7,
        "title": "Production Secret Management & Rotation Policy",
        "content": "All API keys and database credentials must rotate every 90 days via HashiCorp Vault. Hardcoding secrets in git triggers automatic CI alert SEC-KEY-88.",
        "metadata": {"department": "security", "tier": "p1"},
    },
    {
        "id": 8,
        "title": "Kubernetes OOMKilled Memory Limit Guide",
        "content": "Pods terminating with error K8S-OOM-137 exceed container cgroup memory limits. Increase pod spec memory requests and check JVM heap allocation.",
        "metadata": {"department": "infrastructure", "tier": "p1"},
    },
    {
        "id": 9,
        "title": "Customer Data Privacy & GDPR Deletion SLA",
        "content": "When a GDPR right-to-be-forgotten request is logged under ticket PRIV-204, user data across all persistent vector indices and databases must be purged within 30 days.",
        "metadata": {"department": "legal", "tier": "p0"},
    },
    {
        "id": 10,
        "title": "Software Release & Blue-Green Deployment Runbook",
        "content": "Production releases utilize blue-green traffic switching on Envoy gateway. Canary traffic remains at 5 percent for 30 minutes before 100 percent shift.",
        "metadata": {"department": "devops", "tier": "p2"},
    },
]


# Golden Benchmark Test Cases (10 Test Queries)
GOLDEN_BENCHMARK_CASES: List[EvalCase] = [
    # 1. Exact Lexical Code Search (Tests Sparse BM25 advantage)
    EvalCase(
        query="ERR-NET-9002 firewall rule packet drops",
        expected_doc_id=1,
        ground_truth_answer="Inspect firewall rule ERR-NET-9002 and restart eth0 if latency exceeds 200ms.",
        query_type="exact_code",
        notes="Requires exact keyword matching on technical error code ERR-NET-9002.",
    ),
    EvalCase(
        query="SEC-AUTH-401 SAML token expiration",
        expected_doc_id=3,
        ground_truth_answer="SEC-AUTH-401 indicates an expired SAML assertion. Reset OAuth2 tokens in enterprise portal.",
        query_type="exact_code",
        notes="Tests exact security error token retrieval.",
    ),
    EvalCase(
        query="K8S-OOM-137 container crash",
        expected_doc_id=8,
        ground_truth_answer="K8S-OOM-137 indicates container exceeded cgroup memory limits. Increase memory requests in pod spec.",
        query_type="exact_code",
        notes="Tests exact Kubernetes exit code matching.",
    ),

    # 2. Semantic Intent Search (Tests Dense Vector Embedding advantage)
    EvalCase(
        query="How much money can I spend on food when traveling abroad for work?",
        expected_doc_id=2,
        ground_truth_answer="Meals for international travel are capped at $100 per diem.",
        query_type="semantic",
        notes="Paraphrased query; does not mention 'per diem' or 'expense policy' explicitly.",
    ),
    EvalCase(
        query="Can I get money from the company to buy a desk and monitor for my home office?",
        expected_doc_id=6,
        ground_truth_answer="Full-time remote workers receive an annual $1,000 USD home office equipment stipend renewable each January.",
        query_type="semantic",
        notes="No exact keyword overlap with 'stipend' or 'remote work policy'.",
    ),
    EvalCase(
        query="How long do we have to delete all customer records when someone requests account removal?",
        expected_doc_id=9,
        ground_truth_answer="All user data across persistent stores must be purged within 30 days under GDPR policy PRIV-204.",
        query_type="semantic",
        notes="Conceptual match with GDPR right-to-be-forgotten SLA.",
    ),

    # 3. Hybrid Technical Concept Search (Tests Reciprocal Rank Fusion combination)
    EvalCase(
        query="Deploying NVIDIA A100 GPU drivers with helm chart for model training",
        expected_doc_id=4,
        ground_truth_answer="Use helm chart v3 with NVIDIA A100 daemonsets and ensure CUDA 12.4 drivers are linked.",
        query_type="hybrid",
        notes="Combines natural language intent with specific hardware identifiers.",
    ),
    EvalCase(
        query="PostgreSQL primary database crash Patroni failover SLA",
        expected_doc_id=5,
        ground_truth_answer="Patroni triggers automatic failover to the us-central1-b replica within 15 seconds on ERR-DB-5003.",
        query_type="hybrid",
        notes="Combines database concepts with error code ERR-DB-5003.",
    ),
    EvalCase(
        query="Blue green canary release traffic percentage on Envoy gateway",
        expected_doc_id=10,
        ground_truth_answer="Canary traffic remains at 5% for 30 minutes before 100% blue-green traffic cutover on Envoy.",
        query_type="hybrid",
        notes="Combines DevOps architecture with specific percentage metrics.",
    ),

    # 4. Negative / Out-of-Corpus Query (Tests Hallucination Resistance & Fallback)
    EvalCase(
        query="What is the company policy regarding bringing pet dogs to the office?",
        expected_doc_id=None,
        ground_truth_answer="No matching corporate policy exists for pet access in the office.",
        query_type="negative",
        notes="Out of distribution query; the system should not produce a confident false-positive match.",
    ),
]


def get_evaluation_documents() -> List[Dict[str, Any]]:
    """Returns the curated benchmark enterprise corpus."""
    return EVALUATION_DOCUMENTS


def get_golden_benchmark_cases() -> List[EvalCase]:
    """Returns the golden test set with expected document references."""
    return GOLDEN_BENCHMARK_CASES
