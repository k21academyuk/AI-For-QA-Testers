"""
Wikipedia Tool Agent — retrieves relevant Wikipedia articles.

How it works:
1. Searches Wikipedia for articles matching the query
2. Returns article summaries as knowledge context

Real-world equivalent:
  In an enterprise, replace this with a Confluence/Notion/SharePoint
  wiki connector that searches your internal knowledge base.
"""

from pydantic import BaseModel
from config import settings


class WikiResult(BaseModel):
    """A Wikipedia article result."""
    title: str
    summary: str
    url: str


def search_wikipedia(query: str, max_results: int = 2) -> list[WikiResult]:
    """
    Search Wikipedia and return article summaries.
    Returns empty list if Wikipedia is disabled.
    """
    if not settings.WIKIPEDIA_ENABLED:
        return []

    results = []

    try:
        import wikipedia

        # Search for relevant articles
        search_results = wikipedia.search(query + " software testing", results=max_results)

        for title in search_results:
            try:
                page = wikipedia.page(title, auto_suggest=False)
                # Take first ~1500 chars of the summary
                summary = page.summary[:1500]
                results.append(
                    WikiResult(
                        title=page.title,
                        summary=summary,
                        url=page.url,
                    )
                )
            except (wikipedia.DisambiguationError, wikipedia.PageError):
                continue

    except ImportError:
        print("[Wikipedia] wikipedia package not installed. Skipping.")
    except Exception as e:
        print(f"[Wikipedia] Search error: {e}")

    return results
