"""
LLM Provider Factory — switches between OpenAI and Anthropic.
"""

from langchain_core.language_models import BaseChatModel
from config import settings


def get_llm(temperature: float = 0.0) -> BaseChatModel:
    """Return the configured LLM instance."""
    if settings.LLM_PROVIDER == "anthropic":
        from langchain_anthropic import ChatAnthropic

        if not settings.ANTHROPIC_API_KEY:
            raise ValueError(
                "ANTHROPIC_API_KEY not set in .env — required when LLM_PROVIDER=anthropic"
            )
        return ChatAnthropic(
            model=settings.ANTHROPIC_MODEL,
            anthropic_api_key=settings.ANTHROPIC_API_KEY,
            temperature=temperature,
            max_tokens=4096,
        )
    else:
        from langchain_openai import ChatOpenAI

        if not settings.OPENAI_API_KEY:
            raise ValueError(
                "OPENAI_API_KEY not set in .env — required when LLM_PROVIDER=openai"
            )
        return ChatOpenAI(
            model=settings.OPENAI_MODEL,
            openai_api_key=settings.OPENAI_API_KEY,
            temperature=temperature,
        )


def get_embeddings():
    """Return the OpenAI embeddings model (used for FAISS regardless of LLM provider)."""
    from langchain_openai import OpenAIEmbeddings

    if not settings.OPENAI_API_KEY:
        raise ValueError(
            "OPENAI_API_KEY is required for embeddings (FAISS vector store), "
            "even when using Anthropic as LLM provider."
        )
    return OpenAIEmbeddings(
        model=settings.EMBEDDING_MODEL,
        openai_api_key=settings.OPENAI_API_KEY,
    )
