"""
Minimal MCP (Model Context Protocol) Server for Qdrant Enterprise Search.
Exposes QdrantHybridEngine search as a standard MCP tool over stdio.
"""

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
        f"[{hit['title']}] (score={hit['score']})\n{hit['content']}"
        for hit in hits
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
