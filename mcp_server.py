"""
MCP (Model Context Protocol) Server for Qdrant Enterprise Search.
Exposes QdrantHybridEngine search as a standard MCP tool over stdio.
"""

import json

from mcp.server.mcpserver import MCPServer

mcp = MCPServer("qdrant-enterprise-search")


@mcp.tool()
def search_enterprise_docs(
    query: str,
    collection_name: str = "company_policy_test",
    limit: int = 3,
) -> str:
    """Search corporate documents in Qdrant using Hybrid Search (Dense + BM25 RRF)."""
    from hybrid_search_engine import QdrantHybridEngine

    engine = QdrantHybridEngine(collection_name=collection_name)
    try:
        hits = engine.hybrid_search(query=query, limit=limit)
    finally:
        engine.client.close()

    if not hits:
        return "No matching documents found."

    return "\n\n".join(
        f"[{hit['title']}] (score={hit['score']})\n{hit['content']}" for hit in hits
    )


@mcp.tool()
def ingest_pdf_docs(
    pdf_path: str,
    collection_name: str = "company_policy_test",
) -> str:
    """Extracts tables and overlapping text chunks from a PDF and index then into Qdrant."""

    from hybrid_search_engine import QdrantHybridEngine
    from pdf_ingestion import ingest_pdf_to_qdrant

    engine = QdrantHybridEngine(collection_name=collection_name)

    try:
        count = ingest_pdf_to_qdrant(pdf_path=pdf_path, engine=engine)
    finally:
        engine.client.close()

    return f"Indexed {count} chunks/tables from '{pdf_path}' into '{collection_name}'."


@mcp.resource("qdrant://stats/{collection_name}")
def get_collection_stats(collection_name: str) -> str:
    """Read live Qdrant telemetry (point count, vector size, fusion mode) for a collection."""
    from hybrid_search_engine import QdrantHybridEngine

    engine = QdrantHybridEngine(collection_name=collection_name)

    try:
        stats = engine.get_telemetry()
    finally:
        engine.client.close()

    return json.dumps(stats, indent=2)


if __name__ == "__main__":
    mcp.run(transport="stdio")
