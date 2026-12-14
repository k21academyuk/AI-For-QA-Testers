"""
RAG Orchestrator — combines internal FAISS retrieval with live multi-source
tool agents, then synthesizes a cited answer using Claude on Bedrock.

Pipeline:
  1. Search internal FAISS knowledge base (always)
  2. Search YouTube transcripts (if enabled)
  3. Search Wikipedia (if enabled)
  4. Search Web via Tavily (if API key set)
  5. Merge all sources with provenance tags
  6. Send to Claude on Bedrock for synthesis with source citations
"""

from pydantic import BaseModel, Field
from langchain_core.messages import SystemMessage, HumanMessage

from agents.internal_retriever import search_internal_kb
from agents.youtube_agent import search_youtube
from agents.wikipedia_agent import search_wikipedia
from agents.web_search_agent import search_web
from utils.bedrock_client import get_llm


SYNTHESIZER_PROMPT = """You are an expert QA and test engineering assistant. You have been provided
with context from multiple knowledge sources. Your job is to:

1. Synthesize the information into a clear, actionable answer
2. ALWAYS cite your sources using [Source: <name>] tags
3. If sources conflict, acknowledge the conflict and explain both perspectives
4. If the context doesn't contain enough information, say so explicitly
5. Prioritize actionable, practical guidance over theoretical explanations

For each claim or recommendation, cite which source it came from.
If you use information from multiple sources, cite all of them.

Source types you may see:
- [Internal KB: <filename>] — from the organization's internal knowledge base
- [YouTube: <video title>] — from a YouTube video transcript
- [Wikipedia: <article title>] — from a Wikipedia article
- [Web: <page title>] — from a web search result

Always structure your answer with clear sections when the topic is complex."""


class SourceContext(BaseModel):
    """A piece of context with its provenance."""
    content: str
    source_type: str  # internal_kb, youtube, wikipedia, web
    source_name: str
    relevance: float = 0.0


class OrchestratorResponse(BaseModel):
    """Full response from the RAG orchestrator."""
    query: str
    answer: str
    sources_used: list[str]
    source_count: dict = Field(default_factory=dict)
    retrieval_details: list[SourceContext] = Field(default_factory=list)


def gather_context(query: str) -> list[SourceContext]:
    """
    Search all enabled sources in parallel-ready fashion.
    Returns a merged list of contexts with provenance.
    """
    all_contexts: list[SourceContext] = []

    # 1. Internal FAISS (always runs)
    try:
        internal_results = search_internal_kb(query, k=4)
        for r in internal_results:
            all_contexts.append(
                SourceContext(
                    content=r.content,
                    source_type="internal_kb",
                    source_name=r.source,
                    relevance=r.relevance_score,
                )
            )
    except Exception as e:
        print(f"[Internal KB] Error: {e}")

    # 2. YouTube transcripts
    try:
        yt_results = search_youtube(query, max_results=2)
        for r in yt_results:
            if "[Transcript not available" not in r.transcript_excerpt:
                all_contexts.append(
                    SourceContext(
                        content=r.transcript_excerpt,
                        source_type="youtube",
                        source_name=r.title,
                        relevance=0.5,  # YouTube doesn't give relevance scores
                    )
                )
    except Exception as e:
        print(f"[YouTube] Error: {e}")

    # 3. Wikipedia
    try:
        wiki_results = search_wikipedia(query, max_results=2)
        for r in wiki_results:
            all_contexts.append(
                SourceContext(
                    content=r.summary,
                    source_type="wikipedia",
                    source_name=r.title,
                    relevance=0.5,
                )
            )
    except Exception as e:
        print(f"[Wikipedia] Error: {e}")

    # 4. Web search
    try:
        web_results = search_web(query, max_results=3)
        for r in web_results:
            all_contexts.append(
                SourceContext(
                    content=r.content,
                    source_type="web",
                    source_name=r.title,
                    relevance=0.5,
                )
            )
    except Exception as e:
        print(f"[Web] Error: {e}")

    return all_contexts


def build_context_prompt(contexts: list[SourceContext]) -> str:
    """Format all contexts into a single prompt with source labels."""
    if not contexts:
        return "No relevant context was found from any source."

    sections = []
    for ctx in contexts:
        label_map = {
            "internal_kb": f"Internal KB: {ctx.source_name}",
            "youtube": f"YouTube: {ctx.source_name}",
            "wikipedia": f"Wikipedia: {ctx.source_name}",
            "web": f"Web: {ctx.source_name}",
        }
        label = label_map.get(ctx.source_type, ctx.source_name)
        sections.append(f"[Source: {label}]\n{ctx.content}")

    return "\n\n---\n\n".join(sections)


def run_query(query: str) -> OrchestratorResponse:
    """
    Full RAG pipeline: gather multi-source context, synthesize with Bedrock Claude.
    """
    # Step 1: Gather context from all sources
    contexts = gather_context(query)

    # Step 2: Build the prompt
    context_text = build_context_prompt(contexts)

    # Step 3: Synthesize with Claude on Bedrock
    llm = get_llm(temperature=0.1)
    messages = [
        SystemMessage(content=SYNTHESIZER_PROMPT),
        HumanMessage(
            content=f"Context from multiple sources:\n\n{context_text}\n\n---\n\nQuestion: {query}"
        ),
    ]

    response = llm.invoke(messages)

    # Step 4: Compile response with metadata
    sources_used = list(set(
        f"{ctx.source_type}: {ctx.source_name}" for ctx in contexts
    ))

    source_count = {}
    for ctx in contexts:
        source_count[ctx.source_type] = source_count.get(ctx.source_type, 0) + 1

    return OrchestratorResponse(
        query=query,
        answer=response.content.strip(),
        sources_used=sources_used,
        source_count=source_count,
        retrieval_details=contexts,
    )
