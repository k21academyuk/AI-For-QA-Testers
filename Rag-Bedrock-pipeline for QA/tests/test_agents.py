"""
Unit tests for tool agents and orchestrator — no AWS/LLM calls needed.
Run with: pytest tests/test_agents.py -v
"""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.orchestrator import SourceContext, OrchestratorResponse, build_context_prompt
from agents.internal_retriever import RetrievalResult
from agents.youtube_agent import YouTubeResult
from agents.wikipedia_agent import WikiResult
from agents.web_search_agent import WebSearchResult


class TestSourceContext:
    def test_internal_kb_context(self):
        ctx = SourceContext(
            content="Test content",
            source_type="internal_kb",
            source_name="test_doc.md",
            relevance=0.85,
        )
        assert ctx.source_type == "internal_kb"
        assert ctx.relevance == 0.85

    def test_youtube_context(self):
        ctx = SourceContext(
            content="Video transcript",
            source_type="youtube",
            source_name="Test Video Title",
        )
        assert ctx.source_type == "youtube"

    def test_relevance_default(self):
        ctx = SourceContext(
            content="text",
            source_type="wikipedia",
            source_name="Article",
        )
        assert ctx.relevance == 0.0


class TestBuildContextPrompt:
    def test_empty_contexts(self):
        result = build_context_prompt([])
        assert "No relevant context" in result

    def test_single_internal_context(self):
        contexts = [
            SourceContext(
                content="Boundary value analysis tests at exact boundaries.",
                source_type="internal_kb",
                source_name="test_case_design.md",
            )
        ]
        result = build_context_prompt(contexts)
        assert "[Source: Internal KB: test_case_design.md]" in result
        assert "Boundary value analysis" in result

    def test_multi_source_context(self):
        contexts = [
            SourceContext(content="From FAISS", source_type="internal_kb", source_name="doc.md"),
            SourceContext(content="From YT", source_type="youtube", source_name="Video"),
            SourceContext(content="From Wiki", source_type="wikipedia", source_name="Article"),
            SourceContext(content="From Web", source_type="web", source_name="Page"),
        ]
        result = build_context_prompt(contexts)
        assert "[Source: Internal KB: doc.md]" in result
        assert "[Source: YouTube: Video]" in result
        assert "[Source: Wikipedia: Article]" in result
        assert "[Source: Web: Page]" in result
        # All 4 sources separated by ---
        assert result.count("---") == 3


class TestResultSchemas:
    def test_retrieval_result(self):
        r = RetrievalResult(
            content="test", source="doc.md", relevance_score=0.9
        )
        assert r.relevance_score == 0.9

    def test_retrieval_result_bounds(self):
        with pytest.raises(ValueError):
            RetrievalResult(content="test", source="doc.md", relevance_score=1.5)

    def test_youtube_result(self):
        r = YouTubeResult(
            title="Test Video",
            video_id="abc123",
            transcript_excerpt="Some transcript text",
            url="https://youtube.com/watch?v=abc123",
        )
        assert r.video_id == "abc123"

    def test_wiki_result(self):
        r = WikiResult(
            title="Software Testing",
            summary="Software testing is...",
            url="https://en.wikipedia.org/wiki/Software_testing",
        )
        assert "Software testing" in r.summary

    def test_web_result(self):
        r = WebSearchResult(
            title="Test Page",
            content="Page content here",
            url="https://example.com/page",
        )
        assert r.url.startswith("https://")

    def test_orchestrator_response(self):
        r = OrchestratorResponse(
            query="test query",
            answer="test answer",
            sources_used=["internal_kb: doc.md"],
            source_count={"internal_kb": 2, "wikipedia": 1},
        )
        assert r.source_count["internal_kb"] == 2
        assert len(r.sources_used) == 1
