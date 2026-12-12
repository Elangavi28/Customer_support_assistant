"""Knowledge base search tool backed by the FAISS retriever."""

from typing import Any
from pydantic import BaseModel, Field

from app.rag.retriever import retrieve
from app.tools.registry import ToolContext, ToolSpec


class SearchKnowledgeBaseArgs(BaseModel):
    """Arguments for search_knowledge_base."""

    query: str = Field(..., min_length=2, max_length=300, description="FAQ search query")


def search_knowledge_base_handler(
    ctx: ToolContext, args: SearchKnowledgeBaseArgs
) -> dict[str, Any]:
    """Search the FAQ knowledge base and return matching chunks with sources."""
    results = retrieve(args.query)
    return {
        "ok": True,
        "results": results,
    }


SEARCH_KB_SPEC = ToolSpec(
    name="search_knowledge_base",
    description="Search the store FAQ knowledge base for shipping, returns, warranty, account, or payment policies.",
    args_model=SearchKnowledgeBaseArgs,
    handler=search_knowledge_base_handler,
)
