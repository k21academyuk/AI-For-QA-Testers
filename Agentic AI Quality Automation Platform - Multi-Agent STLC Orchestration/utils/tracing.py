"""
Optional LangSmith tracing setup.
Gracefully skips if no API key is configured.
"""

import os
from config import settings


def setup_tracing() -> bool:
    """
    Configure LangSmith tracing if credentials are available.
    Returns True if tracing is active, False otherwise.
    """
    if settings.LANGSMITH_API_KEY and settings.LANGCHAIN_TRACING:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGSMITH_API_KEY"] = settings.LANGSMITH_API_KEY
        os.environ["LANGCHAIN_PROJECT"] = settings.LANGSMITH_PROJECT
        return True

    # Ensure tracing is off
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    return False
