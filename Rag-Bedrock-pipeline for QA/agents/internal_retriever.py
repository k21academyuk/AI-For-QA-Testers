"""
Internal Knowledge Base Retriever — searches FAISS vector store
using Bedrock Titan embeddings. This is the enterprise-realistic component.

In production, this would search your:
- Test plans, bug databases, regression docs
- Confluence/Notion wikis
- Jira defect history
- Internal training materials
"""

from pydantic import BaseModel, Field
from knowledge_base.ingest import load_vectorstore

_vectorstore = None


class RetrievalResult(BaseModel):
    """Structured result from internal knowledge base search."""
    content: str
    source: str
    relevance_score: float = Field(ge=0.0, le=1.0)


def _get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = load_vectorstore()
    return _vectorstore


def search_internal_kb(query: str, k: int = 4) -> list[RetrievalResult]:
    """
    Search the internal FAISS knowledge base.
    Returns ranked results with source attribution and relevance scores.
    """
    vectorstore = _get_vectorstore()
    docs_with_scores = vectorstore.similarity_search_with_score(query, k=k)

    results = []
    for doc, score in docs_with_scores:
        # FAISS L2 distance: lower = better. Convert to 0-1 relevance.
        relevance = max(0.0, min(1.0, 1.0 - (score / 2.0)))
        results.append(
            RetrievalResult(
                content=doc.page_content,
                source=doc.metadata.get("source", "internal_kb"),
                relevance_score=round(relevance, 3),
            )
        )

    return results
