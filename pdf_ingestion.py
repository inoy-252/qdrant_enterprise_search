"""
Messy PDF & Table Ingestion Helpers.
Extracts body text and structured tables from PDFs using pdfplumber,
converts tables to Markdown, and splits long text into overlapping chunks.
"""

import argparse
from pathlib import Path
from typing import Any

import pdfplumber


def table_to_markdown(table: list[list[str | None]]) -> str:
    """Converts a pdfplumber table (list of rows) into a Markdown table string."""
    if not table:
        return ""

    cleaned_rows: list[list[str]] = []
    for row in table:
        cleaned = [
            (cell or "").replace("\n", " ").strip()
            for cell in row
        ]
        if any(cleaned):
            cleaned_rows.append(cleaned)

    if not cleaned_rows:
        return ""

    header = "| " + " | ".join(cleaned_rows[0]) + " |"
    separator = "| " + " | ".join("---" for _ in cleaned_rows[0]) + " |"
    body = [
        "| " + " | ".join(row) + " |"
        for row in cleaned_rows[1:]
    ]
    return "\n".join([header, separator, *body])


def chunk_text(
    text: str, chunk_size: int = 500, overlap: int = 100
) -> list[str]:
    """Splits text into overlapping character chunks to preserve boundary context."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(cleaned), step):
        piece = cleaned[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(cleaned):
            break
    return chunks


def extract_pdf_chunks(
    pdf_path: str, chunk_size: int = 500, overlap: int = 100
) -> list[dict[str, Any]]:
    """
    Extracts tables (as Markdown) and overlapping text chunks from every page
    of a PDF, formatted for QdrantHybridEngine ingestion.
    """
    source_name = Path(pdf_path).name
    records: list[dict[str, Any]] = []
    next_id = 1

    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            for table in page.extract_tables():
                md_table = table_to_markdown(table)
                if md_table:
                    records.append(
                        {
                            "id": next_id,
                            "title": f"{source_name} (Page {page_num} Table)",
                            "content": md_table,
                            "metadata": {
                                "source": source_name,
                                "page": page_num,
                                "type": "table",
                            },
                        }
                    )
                    next_id += 1

            raw_text = page.extract_text() or ""
            for chunk in chunk_text(raw_text, chunk_size=chunk_size, overlap=overlap):
                records.append(
                    {
                        "id": next_id,
                        "title": f"{source_name} (Page {page_num})",
                        "content": chunk,
                        "metadata": {
                            "source": source_name,
                            "page": page_num,
                            "type": "text",
                        },
                    }
                )
                next_id += 1

    return records


def ingest_pdf_to_qdrant(
    pdf_path: str,
    engine: Any,
    chunk_size: int = 500,
    overlap: int = 100,
) -> int:
    """Extracts PDF chunks and indexes them into QdrantHybridEngine."""
    records = extract_pdf_chunks(
        pdf_path=pdf_path,
        chunk_size=chunk_size,
        overlap=overlap,
    )
    if not records:
        return 0
    engine.index_batch(records)
    return len(records)


def main() -> None:
    """CLI entrypoint to ingest a PDF into Qdrant and optionally run a test query."""
    from hybrid_search_engine import QdrantHybridEngine

    parser = argparse.ArgumentParser(description="Ingest a PDF into Qdrant Hybrid Search.")
    parser.add_argument("pdf_path", help="Path to the PDF file to ingest.")
    parser.add_argument("--collection", default="pdf_knowledge_base", help="Qdrant collection name.")
    parser.add_argument("--query", default=None, help="Optional search query to run after indexing.")
    args = parser.parse_args()

    engine = QdrantHybridEngine(collection_name=args.collection)
    try:
        count = ingest_pdf_to_qdrant(args.pdf_path, engine)
        print(f"Indexed {count} chunks/tables from {args.pdf_path} into '{args.collection}'.")

        if args.query and count > 0:
            hits = engine.hybrid_search(args.query, limit=3)
            for idx, hit in enumerate(hits, start=1):
                print(f"[{idx}] {hit['title']} (score={hit['score']})\n{hit['content']}\n")
    finally:
        engine.client.close()


if __name__ == "__main__":
    main()
