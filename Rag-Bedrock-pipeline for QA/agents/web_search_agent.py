"""
Web Search Tool Agent — searches the web via Tavily API.

How it works:
1. Sends the query to Tavily's search API
2. Returns relevant web page excerpts with URLs

Tavily is recommended over SerpAPI because:
- 1,000 free searches/month (no credit card required for free tier)
- Returns clean extracted content, not just snippets
- Built specifically for LLM/RAG use cases

Real-world equivalent:
  In an enterprise, replace this with an internal documentation
  portal search (e.g., Elasticsearch over your docs site, or
  Stack Overflow for Teams API).
"""

from pydantic import BaseModel
from config import settings


class WebSearchResult(BaseModel):
    """A web search result."""
    title: str
    content: str
    url: str


def search_web(query: str, max_results: int = 3) -> list[WebSearchResult]:
    """
    Search the web via Tavily API.
    Returns empty list if TAVILY_API_KEY is not configured.
    """
    if not settings.TAVILY_API_KEY:
        return []

    results = []

    try:
        from tavily import TavilyClient

        client = TavilyClient(api_key=settings.TAVILY_API_KEY)
        response = client.search(
            query=query + " software testing QA",
            max_results=max_results,
            search_depth="basic",
        )

        for item in response.get("results", []):
            results.append(
                WebSearchResult(
                    title=item.get("title", "Unknown"),
                    content=item.get("content", "")[:1500],
                    url=item.get("url", ""),
                )
            )

    except ImportError:
        print("[Web] tavily-python not installed. Skipping web search.")
    except Exception as e:
        print(f"[Web] Search error: {e}")

    return results
