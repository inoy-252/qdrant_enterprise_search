# Qdrant Enterprise Vector Search & Caching Engine

[![CI Pipeline](https://github.com/inoy-252/qdrant_enterprise_search/actions/workflows/ci.yml/badge.svg)](https://github.com/inoy-252/qdrant_enterprise_search/actions/workflows/ci.yml)

High-performance semantic vector retrieval and caching engine leveraging Qdrant and Google Gemini dense embeddings.

---

## Architecture Overview

Traditional relational databases and linear SQLite scans degrade to $O(N)$ latency when searching through large-scale document corpora or cached vector spaces. This engine implements:

- **HNSW (Hierarchical Navigable Small World) Indexing:** Multi-layer skip-graph vector traversal delivering sub-millisecond similarity lookups.
- **Dense Embeddings:** 768-dimensional representations generated via Google Gemini (`gemini-embedding-001`).
- **Disk-Backed Persistence:** Embedded local storage without external server dependencies.

---

## Quickstart

### Prerequisites
- Python 3.10+
- Google Gemini API Key

### Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
### Running Automated Tests

Execute the hermetic, offline test suite with `pytest`:
```bash
pytest -v
```


### Environment Configuration
Create a `.env` file in the project root:
```env
GEMINI_API_KEY=your_gemini_api_key_here
```

---

## Automated Evaluation & Benchmarks

To verify search quality beyond manual spot-checks, the repository includes an automated evaluation suite built around a 10-document enterprise corpus and 10 golden test queries (`evaluation_dataset.py`) covering exact error codes, paraphrased questions, and hybrid queries.

### 1. Retrieval Benchmark (`retrieval_evaluator.py`)
Compares Dense embeddings, Sparse BM25 keyword matching, and Hybrid Reciprocal Rank Fusion (RRF) across 9 positive test queries (top-3 results):

| Search Mode | Hit Rate@3 | Mean Reciprocal Rank (MRR) | Notes |
| :--- | :---: | :---: | :--- |
| **Dense (Gemini Embeddings)** | 100.0% | 1.000 | Ranked the target document first on all 9 queries. |
| **Sparse (BM25)** | 88.9% | 0.889 | 100% on error codes, dropped to 66.7% on paraphrased queries. |
| **Hybrid (RRF Fusion)** | 100.0% | 0.926 | Found every target document within top 3 across all query types. |

Run the retrieval benchmark:
```bash
python retrieval_evaluator.py
```

### 2. End-to-End RAG Grading with RAGAS (`ragas_evaluator.py`)
Uses Gemini (`gemini-3.5-flash-lite`) as an automated judge to grade generated answers against the retrieved Qdrant contexts and ground-truth reference answers:

| Metric | Score | What It Measures |
| :--- | :---: | :--- |
| **Context Recall** | 1.0000 | Whether search retrieved all facts needed to match the answer key. |
| **Faithfulness** | 0.9630 | Whether generated answers stayed grounded in the retrieved text. |
| **Context Precision** | 0.9167 | Whether the most relevant documents were ranked at the top. |

Run the RAGAS evaluation:
```bash
python ragas_evaluator.py
```

---

## PDF & Table Ingestion (`pdf_ingestion.py`)

Extracts messy multi-page corporate PDFs into Qdrant without breaking table columns or cutting sentences at chunk boundaries:

- **Table Extraction:** Uses `pdfplumber` to pull out tables separately and convert them into Markdown rows so column relationships stay intact.
- **Overlap Chunking:** Splits body text into 500-character chunks with a 100-character overlap to preserve context across boundaries.
- **Direct Indexing:** `ingest_pdf_to_qdrant(pdf_path, engine)` packages tables and text chunks with page/source metadata and indexes them into `QdrantHybridEngine`.

---

## Model Context Protocol (MCP) Server (`mcp_server.py`)

Exposes Qdrant search and PDF ingestion as a standard MCP server over `stdio` so any MCP-compatible AI client (Claude Desktop, Cursor, Antigravity) can discover and use the knowledge base:

- **Tool — `search_enterprise_docs`:** Runs Hybrid Search (Dense + BM25 RRF) across any Qdrant collection.
- **Tool — `ingest_pdf_docs`:** Extracts tables and overlapping chunks from a PDF and indexes them directly into Qdrant.
- **Resource — `qdrant://stats/{collection_name}`:** Returns live collection telemetry (point count, vector dimensions, fusion mode) as formatted JSON.

Run the MCP server over `stdio`:
```bash
python mcp_server.py
```

---

## Author
Yasir Ahmad Lone (@inoy-252)
