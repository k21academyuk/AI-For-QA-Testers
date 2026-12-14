"""
YouTube Tool Agent — searches YouTube and retrieves video transcripts.

How it works:
1. Searches YouTube for relevant videos on the query topic
2. Retrieves the transcript (auto-generated or manual captions)
3. Returns the transcript text as knowledge context

Real-world equivalent:
  In an enterprise, you'd replace this with an S3-based search over
  your internal training video transcripts, sprint demo recordings,
  or knowledge-sharing session recordings.
"""

from pydantic import BaseModel, Field
from config import settings


class YouTubeResult(BaseModel):
    """A YouTube search result with transcript."""
    title: str
    video_id: str
    transcript_excerpt: str
    url: str


def search_youtube(query: str, max_results: int = 2) -> list[YouTubeResult]:
    """
    Search YouTube and retrieve transcripts for top results.
    Returns empty list if YouTube is disabled or transcripts unavailable.
    """
    if not settings.YOUTUBE_ENABLED:
        return []

    results = []

    try:
        from youtubesearchpython import VideosSearch
        from youtube_transcript_api import YouTubeTranscriptApi
        from youtube_transcript_api._errors import (
            TranscriptsDisabled,
            NoTranscriptFound,
        )

        # Search YouTube
        search = VideosSearch(query + " software testing QA", limit=max_results)
        search_results = search.result().get("result", [])

        for video in search_results:
            video_id = video.get("id", "")
            title = video.get("title", "Unknown")

            # Try to get transcript
            transcript_text = ""
            try:
                transcript_list = YouTubeTranscriptApi.get_transcript(video_id)
                # Take first ~2000 chars of transcript
                full_text = " ".join(entry["text"] for entry in transcript_list)
                transcript_text = full_text[:2000]
            except (TranscriptsDisabled, NoTranscriptFound):
                transcript_text = f"[Transcript not available for: {title}]"
            except Exception:
                transcript_text = f"[Could not retrieve transcript for: {title}]"

            results.append(
                YouTubeResult(
                    title=title,
                    video_id=video_id,
                    transcript_excerpt=transcript_text,
                    url=f"https://youtube.com/watch?v={video_id}",
                )
            )

    except ImportError:
        print("[YouTube] youtube-search-python or youtube-transcript-api not installed. Skipping.")
    except Exception as e:
        print(f"[YouTube] Search error: {e}")

    return results
