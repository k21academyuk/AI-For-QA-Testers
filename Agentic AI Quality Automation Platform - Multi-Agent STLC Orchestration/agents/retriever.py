"""
RAG Retriever Agent — answers queries using the STLC knowledge base
via FAISS similarity search + LLM synthesis.
"""

from langchain_core.messages import SystemMessage, HumanMessage
from guardrails.validator import RetrievalOutput
from knowledge_base.ingest import load_vectorstore
from utils.llm_factory import get_llm


RETRIEVER_SYSTEM_PROMPT = """You are a knowledgeable QA engineering assistant. Use ONLY the provided
context documents to answer the user's question. If the context does not contain enough
information to fully answer, say so explicitly and provide what you can.

Rules:
- Base your answer strictly on the provided context
- Cite which document(s) your answer comes from
- If multiple documents are relevant, synthesize information from all of them
- Be specific and actionable in your recommendations
- If the query is outside the scope of the provided context, acknowledge the limitation"""


# Cache the vector store to avoid reloading on every call
_vectorstore = None


def _get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = load_vectorstore()
    return _vectorstore


def retrieve_and_answer(query: str, k: int = 4) -> RetrievalOutput:
    """
    Search the knowledge base and synthesize an answer.
    Uses FAISS similarity search + LLM generation.
    """
    vectorstore = _get_vectorstore()

    # Retrieve relevant chunks
    docs_with_scores = vectorstore.similarity_search_with_score(query, k=k)

    if not docs_with_scores:
        return RetrievalOutput(
            answer="No relevant documents found in the knowledge base for this query.",
            source_documents=[],
            relevance_score=0.0,
        )

    # Build context from retrieved chunks
    context_parts = []
    source_docs = []
    total_score = 0.0

    for doc, score in docs_with_scores:
        source = doc.metadata.get("source", "unknown")
        context_parts.append(f"[Source: {source}]\n{doc.page_content}")
        if source not in source_docs:
            source_docs.append(source)
        # FAISS L2 distance: lower = more similar. Convert to 0-1 relevance.
        total_score += max(0.0, 1.0 - (score / 2.0))

    avg_relevance = total_score / len(docs_with_scores)
    context = "\n\n---\n\n".join(context_parts)

    # Synthesize answer
    llm = get_llm(temperature=0.1)
    messages = [
        SystemMessage(content=RETRIEVER_SYSTEM_PROMPT),
        HumanMessage(
            content=f"Context Documents:\n\n{context}\n\n---\n\nQuestion: {query}"
        ),
    ]

    response = llm.invoke(messages)

    return RetrievalOutput(
        answer=response.content.strip(),
        source_documents=source_docs,
        relevance_score=round(min(avg_relevance, 1.0), 3),
    )
